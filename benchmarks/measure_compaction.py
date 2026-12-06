# coding=utf-8
"""Measure the context-size reduction from memory compaction.

Simulates a long-running agent whose per-step reasoning is verbose, then measures how
`write_memory_to_messages(compact_older_than=N)` reduces the number of tokens fed back
into the model. Token counts use tiktoken's `cl100k_base` encoding as a model-agnostic proxy.

    python benchmarks/measure_compaction.py
"""
from smolagents.agents import ToolCallingAgent
from smolagents.memory import ActionStep, TaskStep, ToolCall
from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import Timing

import tiktoken


class DummyModel(Model):
    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        return ChatMessage(role=MessageRole.ASSISTANT, content="")


VERBOSE_THOUGHT = (
    "Thought: I need to carefully interpret the previous observation, cross-reference it with the "
    "original task requirements, check whether the result is consistent with what I have gathered so "
    "far, and then decide on the single most useful next action to take."
)


def build_agent(num_steps: int) -> ToolCallingAgent:
    agent = ToolCallingAgent(tools=[], model=DummyModel())
    agent.memory.steps.append(TaskStep(task="A long multi-step research task requiring many lookups."))
    for i in range(num_steps):
        agent.memory.steps.append(
            ActionStep(
                step_number=i + 1,
                timing=Timing(start_time=0.0, end_time=0.0),
                model_output=VERBOSE_THOUGHT,
                tool_calls=[ToolCall(name="search", arguments={"q": f"query_{i}"}, id=f"call_{i}")],
                observations=f"Observation {i}: the search returned several relevant results.",
            )
        )
    return agent


def text_of(message: ChatMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict))
    return str(content)


def token_count(messages) -> int:
    encoding = tiktoken.get_encoding("cl100k_base")
    return sum(len(encoding.encode(text_of(message))) for message in messages)


def main() -> None:
    num_steps = 30
    keep_recent = 10
    agent = build_agent(num_steps)

    full = agent.write_memory_to_messages()
    compact = agent.write_memory_to_messages(compact_older_than=keep_recent)

    full_tokens = token_count(full)
    compact_tokens = token_count(compact)
    saved = full_tokens - compact_tokens

    print(f"history steps = {num_steps}, keep_recent = {keep_recent} (drop verbose reasoning of the oldest {num_steps - keep_recent} steps)")
    print(f"full context      : {full_tokens} tokens across {len(full)} messages")
    print(f"compacted context : {compact_tokens} tokens across {len(compact)} messages")
    print(f"saved             : {saved} tokens ({saved / full_tokens * 100:.1f}%)")

    # Correctness check: compaction must not drop any fact (observation) from the history.
    compact_text = "\n".join(text_of(message) for message in compact)
    facts = [step.observations for step in agent.memory.steps if isinstance(step, ActionStep) and step.observations]
    missing = [fact for fact in facts if fact not in compact_text]
    print(f"fact preservation : {'OK — all observations present in compacted context' if not missing else 'MISSING: ' + str(missing)}")


if __name__ == "__main__":
    main()
