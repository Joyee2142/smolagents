# coding=utf-8
"""通过 MCP（stdio）把本地 RAG 知识库接入 smolagents，作为 Agent 的工具使用。

原理：
    smolagents 用 `ToolCollection.from_mcp` 启动 RAG 项目的 `rag_mcp_server.py` 作为子进程，
    通过 stdio 走标准 MCP 协议通信，把 server 暴露的两个工具（检索 / 问答）变成 Agent 可调用的 Tool。

前置条件（RAG 侧，见 D:\\rag-knowledge-base-qa）：
    1. `rag_mcp_server.py` 需要改用 `from mcp.server.fastmcp import FastMCP`（而不是独立的 fastmcp 包），
       这样 server 和 smolagents 用的是同一个 `mcp` SDK（1.x），避免协议/依赖版本冲突。
    2. RAG 的依赖（chromadb / sentence-transformers / jieba / rank-bm25 等）必须安装在
       下面 `command` 指定的那个 Python 环境里。

运行：
    python examples/rag_mcp_agent.py "贵公司的年假政策是什么？"

模型：默认用 LiteLLMModel，模型名从环境变量 SMOLAGENTS_MODEL_ID 读取；
    对应的 API key（如 OPENAI_API_KEY / DEEPSEEK_API_KEY）也要在环境里配好。
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from mcp import StdioServerParameters
from smolagents import CodeAgent, ToolCollection
from smolagents.models import LiteLLMModel

# ===== 配置区（按需修改）=====
RAG_DIR = r"D:\rag-knowledge-base-qa"           # RAG 项目根目录
SERVER_SCRIPT = "rag_mcp_server.py"             # MCP server 入口脚本
# RAG 的依赖（chromadb / sentence-transformers / jieba / mcp 等）装在 conda 环境里，
# 所以 MCP server 必须用那个环境的 python 启动，否则子进程一 import 就报缺包。
RAG_PYTHON = r"D:\conda_envs\rag-knowledgebase\python.exe"
MODEL_ID = os.environ.get("SMOLAGENTS_MODEL_ID", "deepseek/deepseek-chat")  # 改成你实际用的模型
# ============================

# 复用 RAG 项目 .env 里的 DEEPSEEK_API_KEY，这样 smolagents 的 Agent 模型（DeepSeek）无需再单独配 key
load_dotenv(os.path.join(RAG_DIR, ".env"))


def build_rag_tool_collection() -> ToolCollection:
    """启动 RAG 的 MCP server（stdio 子进程），返回一个工具集合。

    用 RAG_PYTHON（conda 环境的 python）启动 server，因为 RAG 的依赖装在那个环境里。
    """
    server_parameters = StdioServerParameters(
        command=RAG_PYTHON,
        args=[SERVER_SCRIPT],
        cwd=RAG_DIR,
        env={**os.environ},
    )
    # trust_remote_code=True 表示你信任这个 MCP server 在本机执行的代码
    return ToolCollection.from_mcp(server_parameters, trust_remote_code=True)


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "贵公司的年假政策是什么？"

    model = LiteLLMModel(model_id=MODEL_ID)

    # from_mcp 是 contextmanager：with 块内 server 保持连接，退出时自动关闭
    with build_rag_tool_collection() as tool_collection:
        # 把 MCP 工具挂到 Agent 上；add_base_tools 顺便给个 Python 解释器做兜底
        agent = CodeAgent(tools=[*tool_collection.tools], model=model, add_base_tools=True)
        answer = agent.run(question)

    print("\n===== Agent 最终答案 =====\n")
    print(answer)


if __name__ == "__main__":
    main()
