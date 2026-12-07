# coding=utf-8
"""循环终止与持久化记忆优化的 before/after 基准。

在固定任务集上，对比「baseline」（上游默认配置）与「optimized」（feat/loop-termination-and-memory 分支）
两种 Agent，并报告：

    - `state`          : success | max_steps_error | loop_detected
    - `steps`          : 执行的动作步数
    - `model_calls`    : LLM `generate` 调用次数（主要成本来源）
    - `tokens`         : 累计输入/输出 token（来自 RunResult）
    - `wall_time`      : 秒

两种模式：

    确定性（默认）——脚本化的假模型，零 API 成本、完全可复现：
        python benchmarks/eval_loop.py

    真实模型（可选）——需要环境里有 API key（如 OPENAI_API_KEY）：
        python benchmarks/eval_loop.py --model "openai/gpt-4o-mini"

三个确定性场景各自隔离一个优化点：

    1. happy_path     ——正常完成；证明这些优化不会造成回归。
    2. infinite_loop  ——永远重复同一个工具调用；展示循环断路器提前停止（loop_detected），而不是烧到 max_steps。
    3. never_answers  ——有进展但从不作答；展示 `force_final_answer_on_max_steps=False` 省掉到点时那一次无谓的 LLM 调用。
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
TOKENS_PER_CALL = TokenUsage(input_tokens=100, output_tokens=50)  # 每次模型调用的固定成本代理值


def _tool_call(name: str, arguments: dict, call_id: str) -> ChatMessageToolCall:
    return ChatMessageToolCall(
        id=call_id,
        type="function",
        function=ChatMessageToolCallFunction(name=name, arguments=arguments),
    )


class ScriptedToolCallModel(Model):
    """按脚本逐个回放工具调用（每次 `generate` 一个），之后一直回答 `final_answer`。"""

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
    """永远返回同一个工具调用、从不作答，让 Agent 一直死循环。"""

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
    """用全新模型跑一个场景，分别套用 baseline 或 optimized 两种 Agent 配置。"""
    model = model_factory()
    kwargs = dict(max_steps=max_steps, verbosity_level=LogLevel.OFF)
    if optimized:
        kwargs.update(
            loop_detection={"max_identical_steps": 4},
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
    """返回确定性基准的 (名称, 任务, 模型工厂) 三元组。"""

    def happy_path():
        script = [
            _tool_call("python_interpreter", {"code": "2 * 3"}, "c1"),
            _tool_call("python_interpreter", {"code": "3 + 4"}, "c2"),
        ]
        return ScriptedToolCallModel(script, final_answer="13")

    def infinite_loop():
        return LoopingToolCallModel(_tool_call("python_interpreter", {"code": "2 * 3"}, "c_loop"))

    def never_answers():
        # 每一步参数都不同，因此循环检测不会触发；它只是从不作答。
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
    """提供 `--model` 时使用的一小组真实多步任务。"""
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
