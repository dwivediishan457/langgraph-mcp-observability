# LangGraph MCP & Observability

LangGraph and FastMCP multi-server agent demos paired with Langfuse, LangSmith, and MLflow observability scripts. Built as a compact reference for tool-using agents and LLM tracing workflows.

> **Demo / Data Notice:** This repository uses synthetic/demo inputs and placeholder `.env.example` keys only. No real API keys or private data are included.

## Tech Stack
- **Agents / Tools:** LangGraph, LangChain, FastMCP
- **Observability:** Langfuse, LangSmith, MLflow
- **Language:** Python

## Project Structure
```text
langgraph-mcp-observability/
├── monitoring/
│   ├── langfuse_chatbot.py
│   ├── langsmith_chatbot.py
│   └── mlflow_chatbot.py
├── .env.example
├── .gitignore
├── langchain_mcp.py
├── langraph_mcp.py
├── mcp.json
├── my_server.py
└── requirements.txt
```

## Quick Start
```bash
git clone https://github.com/dwivediishan457/langgraph-mcp-observability.git
cd langgraph-mcp-observability
pip install -r requirements.txt
cp .env.example .env
python langraph_mcp.py
```

## Status
Local portfolio demos intended for development environments with API keys configured in `.env`.
