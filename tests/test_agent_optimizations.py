# coding=utf-8
"""循环终止与持久化记忆优化的测试。

这些测试覆盖 `feat/loop-termination-and-memory` 分支引入的改动：

1. 无进展检测（循环断路器）。
2. 可配置的 `force_final_answer_on_max_steps`（避免无谓的 LLM 调用 + 保住 token 统计）。
3. Checkpoint / resume（AgentMemory.save / load），保留错误类型和指标。
4. `write_memory_to_messages` 里的记忆压缩。
5. resume 后 `step_number` 的续接。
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
    """永远发出同一个工具调用，让 Agent 一直循环，直到断路器触发。"""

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
    """立即给出最终答案。"""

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
    """从不调用 final_answer；并统计模型实际被调用了多少次。"""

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
    # max_identical_steps=4 表示恰好连续 4 个相同步骤才停：
    # 4 个执行步骤 + 1 个终结标记，远早于 max_steps=20。
    assert len(action_steps) == 5

    # 循环检测的终结步骤（token_usage=0）不能污染整轮的聚合。
    assert result.token_usage is not None
    assert result.token_usage.input_tokens == 400  # 4 个执行步骤 × 100


def test_no_progress_detection_disabled_by_default():
    agent = ToolCallingAgent(tools=[PythonInterpreterTool()], model=FakeLoopToolCallModel(), max_steps=3)
    result = agent.run("keep doing the same thing", return_full_result=True)

    # 不开 loop_detection 时，Agent 会跑到 max_steps 并标记为 max_steps_error。
    assert result.state == "max_steps_error"


def test_no_force_final_answer_on_max_steps():
    model = FakeCodeModelNoAnswer()
    agent = CodeAgent(tools=[], model=model, max_steps=2, force_final_answer_on_max_steps=False)

    result = agent.run("compute something", return_full_result=True)

    # 只有 2 个动作步骤调用了模型；没有额外的 provide_final_answer 调用。
    assert model.generate_calls == 2
    assert result.state == "max_steps_error"
    # 终结步骤的 token_usage=0 不能污染整轮聚合。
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
    # 具体的错误类型往返后仍然保留（修复 isinstance 失效的问题）。
    assert isinstance(restored_step.error, AgentMaxStepsError)
    assert str(restored_step.error) == "Reached max steps."
    # 指标被保留（修复 token_usage / timing 丢失的问题）。
    assert restored_step.token_usage.input_tokens == 10
    assert restored_step.token_usage.output_tokens == 5
    assert restored_step.timing.start_time == 0.5
    assert restored_step.timing.end_time == 1.5
    # 工具调用被保留。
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
    # 模拟之前的一次部分运行：一个含 3 个动作步骤的记忆，已存成 checkpoint。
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

    # 与已有步骤 1..3 不冲突；新步骤从 4 继续。
    assert step_numbers == sorted(step_numbers)
    assert step_numbers[-1] >= 4


class CompactionCorrectnessModel(Model):
    """最终答案依赖"事实"（observation）的多步模型，这些事实必须被压缩保留下来。

    第 1-2 步输出冗长思考（压缩允许丢掉）并调用 `search`；只有当两个 observation
    （"Paris" 和 "2.1 million"）都还在（可能被压缩过的）消息历史里时，最终答案才正确。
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
        # 最终答案取决于这两个 observation 是否在压缩后的历史中存活。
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
        """返回关于给定查询的事实。

        Args:
            query: 搜索查询。
        """
        return {"capital of France": "Paris", "population of Paris": "2.1 million"}.get(query, "unknown")

    # 激进压缩：只保留最近一步的思考，更早的步骤只保留事实。
    agent = ToolCallingAgent(tools=[search], model=CompactionCorrectnessModel(), max_steps=10, compact_older_than=1)
    output = agent.run("Tell me the capital of France and its population.")

    # 只有当被压缩步骤的 observation 存活时，答案才正确。
    assert output == "Paris has 2.1 million people"


class LongTaskCompactionModel(Model):
    """15 步任务（14 个信息采集 + 1 个最终答案），其答案需要来自早期、中期和后期步骤的事实。

    前 14 步每一步都输出冗长思考（压缩可丢弃）并调用 `search`；只有当第 1、5、10、14 步的 observation
    都还存活在（压缩后的）历史里时，最终答案才是 "OK" —— 以此证明压缩能保留窗口深处靠前的早期事实，
    而不只是最近的事实。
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
        """返回 key_<n> 形式键对应的值。

        Args:
            query: 要查找的键。
        """
        return "value_" + query.split("_")[1]

    # 对照组：不压缩——显然正确。
    baseline = ToolCallingAgent(tools=[search], model=LongTaskCompactionModel(), max_steps=20)
    # 激进压缩：只保留最近 2 步的思考，其余 12 步只保留事实。
    compact = ToolCallingAgent(tools=[search], model=LongTaskCompactionModel(), max_steps=20, compact_older_than=2)

    assert baseline.run("Gather facts 1 through 14 and report.") == "OK"
    assert compact.run("Gather facts 1 through 14 and report.") == "OK"
