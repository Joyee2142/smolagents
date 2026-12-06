# coding=utf-8
"""Tests for the loop-termination and persistent-memory optimizations.

These tests cover the changes introduced on the `feat/loop-termination-and-memory` branch:

1. No-progress detection (loop circuit breaker).
2. Configurable `force_final_answer_on_max_steps` (avoid a wasted LLM call + preserve token stats).
3. Checkpoint / resume (AgentMemory.save / load) with error-type and metric preservation.
4. Memory compaction in `write_memory_to_messages`.
5. `step_number` continuation after resume.
"""
from smolagents.agents import CodeAgent, ToolCallingAgent
from smolagents.default_tools import PythonInterpreterTool
from smolagents.memory import ActionStep, AgentMemory, TaskStep, ToolCall
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)
from smolagents.monitoring import AgentLogger, LogLevel, Timing, TokenUsage
from smolagents.tools import tool
from smolagents.utils import AgentMaxStepsError


class FakeLoopToolCallModel(Model):
    """Always emits the same tool call, so the agent loops until the circuit breaker fires."""

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="I will call the same tool again.",
            tool_calls=[
                ChatMessageToolCall(
                    id="call_loop",
                    type="function",
                    function=ChatMessageToolCallFunction(name="python_interpreter", arguments={"code": "2*3.6452"}),
                )
            ],
            token_usage=TokenUsage(input_tokens=100, output_tokens=50),
        )


class FakeFinalAnswerModel(Model):
    """Emits a final answer immediately."""

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="I will answer now.",
            tool_calls=[
                ChatMessageToolCall(
                    id="call_final",
                    type="function",
                    function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": "ok"}),
                )
            ],
        )


class FakeCodeModelNoAnswer(Model):
    """Never calls final_answer; counts how many times the model is actually invoked."""

    def __init__(self):
        self.generate_calls = 0

    def generate(self, messages, stop_sequences=None):
        self.generate_calls += 1
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="""Thought: I'll compute something without answering.
<code>
result = 2 + 2
</code>
""",
            token_usage=TokenUsage(input_tokens=10, output_tokens=10),
        )


class DummyModel(Model):
    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        return ChatMessage(role=MessageRole.ASSISTANT, content="")


def test_loop_detection_stops_early():
    agent = ToolCallingAgent(
        tools=[PythonInterpreterTool()],
        model=FakeLoopToolCallModel(),
        max_steps=20,
        loop_detection={"max_identical_steps": 4},
    )
    result = agent.run("keep doing the same thing", return_full_result=True)

    assert result.state == "loop_detected"

    action_steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    # max_identical_steps=4 means it stops only after exactly 4 identical steps:
    # 4 executed steps + 1 terminal marker, well before max_steps=20.
    assert len(action_steps) == 5

    # The terminal loop-detected step (token_usage=0) must not poison the whole-run aggregation.
    assert result.token_usage is not None
    assert result.token_usage.input_tokens == 400  # 4 executed steps × 100


def test_no_progress_detection_disabled_by_default():
    agent = ToolCallingAgent(tools=[PythonInterpreterTool()], model=FakeLoopToolCallModel(), max_steps=3)
    result = agent.run("keep doing the same thing", return_full_result=True)

    # Without loop_detection, the agent runs until max_steps and is marked max_steps_error.
    assert result.state == "max_steps_error"


def test_no_force_final_answer_on_max_steps():
    model = FakeCodeModelNoAnswer()
    agent = CodeAgent(tools=[], model=model, max_steps=2, force_final_answer_on_max_steps=False)

    result = agent.run("compute something", return_full_result=True)

    # Only the 2 action steps call the model; no extra provide_final_answer call is made.
    assert model.generate_calls == 2
    assert result.state == "max_steps_error"
    # token_usage=0 on the terminal step must NOT poison the whole-run aggregation.
    assert result.token_usage is not None
    assert result.token_usage.input_tokens == 20
    assert "Partial result" in result.output


def test_checkpoint_roundtrip_preserves_error_and_metrics(tmp_path):
    null_logger = AgentLogger(level=LogLevel.OFF)
    memory = AgentMemory(system_prompt="test prompt")
    memory.steps.append(TaskStep(task="do something"))
    memory.steps.append(
        ActionStep(
            step_number=1,
            timing=Timing(start_time=0.5, end_time=1.5),
            model_output="some output",
            tool_calls=[ToolCall(name="search", arguments={"q": "x"}, id="call_1")],
            observations="some observation",
            error=AgentMaxStepsError("Reached max steps.", null_logger),
            token_usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
    )

    path = tmp_path / "checkpoint.json"
    memory.save(path)
    restored = AgentMemory.load(path)

    assert len(restored.steps) == 2
    assert restored.system_prompt.system_prompt == "test prompt"

    restored_step = restored.steps[1]
    # The concrete error type survives the round-trip (fixes the isinstance regression).
    assert isinstance(restored_step.error, AgentMaxStepsError)
    assert str(restored_step.error) == "Reached max steps."
    # Metrics are preserved (fixes token_usage / timing loss).
    assert restored_step.token_usage.input_tokens == 10
    assert restored_step.token_usage.output_tokens == 5
    assert restored_step.timing.start_time == 0.5
    assert restored_step.timing.end_time == 1.5
    # Tool calls survive.
    assert restored_step.tool_calls[0].name == "search"
    assert restored_step.tool_calls[0].id == "call_1"


def test_memory_compaction_reduces_context():
    agent = ToolCallingAgent(tools=[], model=DummyModel())
    for i in range(20):
        agent.memory.steps.append(
            ActionStep(
                step_number=i + 1,
                timing=Timing(start_time=0.0, end_time=0.0),
                model_output="verbose reasoning " * 50,
                observations=f"observation {i}",
            )
        )

    full = agent.write_memory_to_messages()
    compact = agent.write_memory_to_messages(compact_older_than=5)

    full_chars = sum(len(str(message.content)) for message in full)
    compact_chars = sum(len(str(message.content)) for message in compact)

    assert compact_chars < full_chars


def test_resume_continues_step_number(tmp_path):
    # Simulate a prior partial run: a memory with 3 action steps, saved as a checkpoint.
    memory = AgentMemory(system_prompt="")
    memory.steps.append(TaskStep(task="do it"))
    for i in range(3):
        memory.steps.append(ActionStep(step_number=i + 1, timing=Timing(start_time=0.0, end_time=0.0)))
    path = tmp_path / "checkpoint.json"
    memory.save(path)

    agent = ToolCallingAgent(tools=[], model=FakeFinalAnswerModel(), max_steps=10)
    agent.run("continue", resume_from=path)

    action_steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    step_numbers = [s.step_number for s in action_steps]

    # No collision with the pre-existing steps 1..3; the new step continues from 4.
    assert step_numbers == sorted(step_numbers)
    assert step_numbers[-1] >= 4


class CompactionCorrectnessModel(Model):
    """Multi-step model whose final answer depends on facts (observations) that compaction must preserve.

    Steps 1-2 emit verbose reasoning (which compaction is allowed to drop) and call `search`; the final
    answer is only correct if BOTH observations ("Paris" and "2.1 million") are still present in the
    (possibly compacted) message history.
    """

    def __init__(self):
        self.calls = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.calls += 1
        context = str(messages)
        if self.calls == 1:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Thought: I first need the capital of France. Let me search for it.",
                tool_calls=[
                    ChatMessageToolCall(
                        id="c1",
                        type="function",
                        function=ChatMessageToolCallFunction(name="search", arguments={"query": "capital of France"}),
                    )
                ],
            )
        if self.calls == 2:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Thought: Now I need its population. Let me search again.",
                tool_calls=[
                    ChatMessageToolCall(
                        id="c2",
                        type="function",
                        function=ChatMessageToolCallFunction(name="search", arguments={"query": "population of Paris"}),
                    )
                ],
            )
        # Final answer depends on the two observations surviving the compacted history.
        answer = "Paris has 2.1 million people" if ("Paris" in context and "2.1 million" in context) else "ERROR: missing context"
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[
                ChatMessageToolCall(
                    id="c3",
                    type="function",
                    function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": answer}),
                )
            ],
        )


def test_compaction_preserves_task_correctness():
    @tool
    def search(query: str) -> str:
        """Return a fact about the given query.

        Args:
            query: The search query.
        """
        return {"capital of France": "Paris", "population of Paris": "2.1 million"}.get(query, "unknown")

    # Aggressive compaction: only the most recent step keeps its reasoning; older steps keep facts only.
    agent = ToolCallingAgent(tools=[search], model=CompactionCorrectnessModel(), max_steps=10, compact_older_than=1)
    output = agent.run("Tell me the capital of France and its population.")

    # The answer is only correct if the observations from compacted steps survived.
    assert output == "Paris has 2.1 million people"


class LongTaskCompactionModel(Model):
    """15-step task (14 fact-gathering + 1 final answer) whose answer needs facts from early, middle and late steps.

    Each of the first 14 steps emits verbose reasoning (droppable under compaction) and calls `search`. The
    final answer is "OK" only if the observations from steps 1, 5, 10 and 14 all survive in the (compacted)
    history — so this proves compaction preserves early facts deep inside the window, not just recent ones.
    """

    NUM_FACT_STEPS = 14
    NEEDED = (1, 5, 10, 14)

    def __init__(self):
        self.calls = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.calls += 1
        context = str(messages)
        if self.calls <= self.NUM_FACT_STEPS:
            i = self.calls
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"Thought: I need fact number {i}. Let me search for it.",
                tool_calls=[
                    ChatMessageToolCall(
                        id=f"c{i}",
                        type="function",
                        function=ChatMessageToolCallFunction(name="search", arguments={"query": f"key_{i}"}),
                    )
                ],
            )
        missing = [f"value_{i}" for i in self.NEEDED if f"value_{i}" not in context]
        answer = "OK" if not missing else f"ERROR: missing {missing}"
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[
                ChatMessageToolCall(
                    id="cfinal",
                    type="function",
                    function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": answer}),
                )
            ],
        )


def test_compaction_preserves_correctness_long_task():
    @tool
    def search(query: str) -> str:
        """Return the value for a key of the form key_<n>.

        Args:
            query: The key to look up.
        """
        return "value_" + query.split("_")[1]

    # Control: no compaction — trivially correct.
    baseline = ToolCallingAgent(tools=[search], model=LongTaskCompactionModel(), max_steps=20)
    # Aggressive compaction: only the last 2 steps keep their reasoning; the other 12 keep facts only.
    compact = ToolCallingAgent(tools=[search], model=LongTaskCompactionModel(), max_steps=20, compact_older_than=2)

    assert baseline.run("Gather facts 1 through 14 and report.") == "OK"
    assert compact.run("Gather facts 1 through 14 and report.") == "OK"
