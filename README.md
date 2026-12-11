# smolagents 循环层优化与 RAG 知识库 MCP 集成

> 基于 [HuggingFace smolagents](https://github.com/huggingface/smolagents) 的个人 fork，专注于 **Agent 循环层**的工程化优化，并把自建的企业 RAG 知识库通过 MCP 协议接入为 Agent 工具。

## 一句话

复现并优化 smolagents 的 ReAct 循环层（终止条件 / 状态持久化 / 记忆压缩），并通过 MCP 把 RAG 知识库接入 Agent，打通「检索 — 推理 — 兜底」的完整链路。

## 核心优化

| 方向 | 内容 | 量化结果 |
|---|---|---|
| **循环终止条件** | 无进展检测（连续 N 步相同工具调用 / 观察无变化 / 重复同一错误即提前终止），替代「跑满 max_steps 再硬凑答案」 | 死循环场景 LLM 调用 11→4（**−63.6%**） |
| **状态持久化** | 为内存态记忆实现 checkpoint / resume，序列化保留错误类型与 token/timing 指标 | 崩溃后可续跑、步号正确接续 |
| **记忆压缩** | 长任务下旧步骤仅保留观察/错误/工具调用等「事实」、丢弃冗长思考 | 30 步长对话 **省 24.5% token**（15 步正确性对照不丢正确性） |
| **缺陷修复** | 定位并修复主循环在 max_steps 处把最后一步重复 yield 的 bug | 流式步数统计不再错乱 |
| **MCP 集成** | 自建 RAG（BM25 + 向量 + RRF 混合检索 + rerank）通过 MCP stdio 接入为 Agent 工具 | 端到端真实查询跑通，Agent 自动检索并输出带引用答案 |

> 详细说明、代码位置、面试映射见 [`docs/优化说明.md`](docs/优化说明.md)。

## 量化基准

`benchmarks/eval_loop.py`（脚本化确定性基准，零 API 成本、可复现）：

| 场景 | baseline（默认配置） | optimized |
|---|---|---|
| 正常完成 | success，3 次调用 | success，3 次调用（**无回归**） |
| 死循环 | max_steps_error，11 次调用 | loop_detected，**4 次调用** |
| 推进但不作答 | 11 次调用（含 1 次到点硬凑） | 10 次调用 |

记忆压缩（`benchmarks/measure_compaction.py`，tiktoken cl100k_base 估算）：30 步历史、保留最近 10 步 → 3834 → 2894 tokens，**省 940 tokens（−24.5%）**。

## 快速开始

```bash
pip install -e .                                            # 安装
python -m pytest tests/test_agent_optimizations.py -v       # 优化相关测试（8 个用例）
python benchmarks/eval_loop.py                              # 循环检测 before/after 基准
python benchmarks/measure_compaction.py                     # 记忆压缩 token 数
```

## MCP 集成（RAG 知识库）

自建的企业知识库问答系统（混合检索 + 重排 + 引用溯源）通过 MCP stdio 接入 smolagents，把「检索」「问答」变成 Agent 可调用的工具，见 `examples/rag_mcp_agent.py`。

## 技术栈

Python · smolagents · MCP · DeepSeek · LiteLLM · ChromaDB · Sentence-Transformers · pytest

## 许可

本仓库是 [huggingface/smolagents](https://github.com/huggingface/smolagents) 的 fork，沿用其开源许可（Apache 2.0）。
