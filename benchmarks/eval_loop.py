# coding=utf-8
"""Before/after benchmark for the loop-termination and persistent-memory optimizations.

This script compares a "baseline" agent (upstream defaults) against an "optimized" agent
(the `feat/loop-termination-and-memory` branch) on a fixed set of tasks, and reports:

    - `state`          : success | max_steps_error | loop_detected
    - `steps`          : number of action steps taken
    - `model_calls`    : number of LLM `generate` invocations (the dominant cost driver)
    - `tokens`         : aggregated input/output tokens (from RunResult)
    - `wall_time`      : seconds

Two modes:

    Deterministic (default) — scripted fake models, zero API cost, fully reproducible:
        python benchmarks/eval_loop.py

    Real model (optional) — requires an API key in your environment (e.g. OPENAI_API_KEY):
        python benchmarks/eval_loop.py --model "openai/gpt-4o-mini"

The three deterministic scenarios each isolate one optimization:

    1. happy_path     — finishes normally; proves the optimizations do not regress.
    2. infinite_loop  — repeats the same tool call forever; shows the loop circuit breaker
                        stopping early (loop_detected) instead of burning to max_steps.
    3. never_answers  — makes progress but never answers; shows `force_final_answer_on_max_steps=False`
                        avoiding the extra wasted LLM call at the deadline.
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from smolagents.agents import ToolCallingAgent
from smolagents.default_tools import PythonInterpreterTool
from smolagents.memory import ActionStep
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)
from smolagents.monitoring import LogLevel, TokenUsage

MAX_STEPS = 10
TOKENS_PER_CALL = TokenUsage(input_tokens=100, output_tokens=50)  # fixed cost proxy per model call


def _tool_call(name: str, arguments: dict, call_id: str) -> ChatMessageToolCall:
    return ChatMessageToolCall(
        id=call_id,
        type="function",
        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
    )


class ScriptedToolCallModel(Model):
    """Plays back a script of tool calls (one per `generate`), then always answers `final_answer`."""

    def __init__(self, script: list[ChatMessageToolCall], final_answer: str = "done"):
        self.script = list(script)
        self.final_answer = final_answer
        self.generate_calls = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.generate_calls += 1
        if self.generate_calls <= len(self.script):
            tool_call = self.script[self.generate_calls - 1]
        else:
            tool_call = _tool_call(
                "final_answer", {"answer": self.final_answer}, f"call_final_{self.generate_calls}"
            )
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[tool_call],
            token_usage=TOKENS_PER_CALL,
        )


class LoopingToolCallModel(Model):
    """Always returns the same tool call; never answers. The agent loops forever."""

    def __init__(self, tool_call: ChatMessageToolCall):
        self.tool_call = tool_call
        self.generate_calls = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.generate_calls += 1
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[self.tool_call],
            token_usage=TOKENS_PER_CALL,
        )


@dataclass
class RunMetrics:
    state: str
    steps: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    wall_time: float


def run_case(model_factory, task: str, optimized: bool, max_steps: int) -> RunMetrics:
    """Run one scenario with a fresh model and either the baseline or optimized agent config."""
    model = model_factory()
    kwargs = dict(max_steps=max_steps, verbosity_level=LogLevel.OFF)
    if optimized:
        kwargs.update(
            loop_detection={"max_identical_steps": 4, "min_steps_to_check": 3},
            force_final_answer_on_max_steps=False,
            compact_older_than=5,
        )
    agent = ToolCallingAgent(tools=[PythonInterpreterTool()], model=model, **kwargs)

    start = time.perf_counter()
    result = agent.run(task, return_full_result=True)
    elapsed = time.perf_counter() - start

    steps = sum(1 for step in agent.memory.steps if isinstance(step, ActionStep))
    token_usage = result.token_usage or TokenUsage(input_tokens=0, output_tokens=0)
    return RunMetrics(
        state=result.state,
        steps=steps,
        model_calls=model.generate_calls,
        input_tokens=token_usage.input_tokens,
        output_tokens=token_usage.output_tokens,
        wall_time=round(elapsed, 3),
    )


def deterministic_scenarios(max_steps: int) -> list[tuple[str, str, callable]]:
    """Return (name, task, model_factory) triples for the deterministic benchmark."""

    def happy_path():
        script = [
            _tool_call("python_interpreter", {"code": "2 * 3"}, "c1"),
            _tool_call("python_interpreter", {"code": "3 + 4"}, "c2"),
        ]
        return ScriptedToolCallModel(script, final_answer="13")

    def infinite_loop():
        return LoopingToolCallModel(_tool_call("python_interpreter", {"code": "2 * 3"}, "c_loop"))

    def never_answers():
        # Different arguments each step, so loop detection does NOT fire; it just never answers.
        script = [_tool_call("python_interpreter", {"code": f"{i} + 1"}, f"c{i}") for i in range(max_steps)]
        return ScriptedToolCallModel(script)

    return [
        ("happy_path", "compute 2*3 then 3+4", happy_path),
        ("infinite_loop", "keep doing the same computation", infinite_loop),
        ("never_answers", "do many computations without answering", never_answers),
    ]


def print_comparison(scenarios: list[tuple[str, str, callable]], max_steps: int) -> list[dict]:
    rows = []
    header = f"{'scenario':<14} {'mode':<10} {'state':<16} {'steps':>6} {'calls':>6} {'in_tok':>8} {'out_tok':>8} {'time(s)':>8}"
    print(header)
    print("-" * len(header))
    for name, task, factory in scenarios:
        for optimized in (False, True):
            metrics = run_case(factory, task, optimized, max_steps)
            mode = "optimized" if optimized else "baseline"
            print(
                f"{name:<14} {mode:<10} {metrics.state:<16} {metrics.steps:>6} "
                f"{metrics.model_calls:>6} {metrics.input_tokens:>8} {metrics.output_tokens:>8} "
                f"{metrics.wall_time:>8}"
            )
            rows.append({"scenario": name, "mode": mode, **asdict(metrics)})
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scenario", "mode", "state", "steps", "model_calls", "input_tokens", "output_tokens", "wall_time"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {path}")


def real_scenarios() -> list[tuple[str, str]]:
    """A small set of real multi-step tasks used when `--model` is provided."""
    return [
        ("real_math", "What is (1234 * 5678) divided by 2? Use a calculator tool step by step."),
        ("real_search", "Look up the current value of pi to 3 decimal places."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Before/after benchmark for the agent loop optimizations.")
    parser.add_argument("--model", type=str, default=None, help="Optional LiteLLM model id, e.g. 'openai/gpt-4o-mini'.")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Maximum steps per run.")
    args = parser.parse_args()

    if args.model:
        from smolagents.models import LiteLLMModel

        def make_factory():
            def factory():
                return LiteLLMModel(model_id=args.model)

            return factory

        scenarios = [(name, task, make_factory()) for name, task in real_scenarios()]
    else:
        scenarios = deterministic_scenarios(args.max_steps)

    rows = print_comparison(scenarios, args.max_steps)
    write_csv(rows, Path(__file__).parent / "results_loop_optimization.csv")


if __name__ == "__main__":
    main()
