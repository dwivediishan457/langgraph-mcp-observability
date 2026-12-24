import os
import re
import json
import asyncio
import functools
from contextlib import AsyncExitStack
from typing import TypedDict
from dotenv import load_dotenv
load_dotenv()


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END


# SECTION 2: CONFIGURATION

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

MCP_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp.json")


# SECTION 3: LOAD THE MCP SERVER LIST FROM YOUR LOCAL mcp.json FILE

def load_mcp_config(path: str) -> dict:
    print(f"Reading MCP server list from: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)

    servers = raw_config["mcpServers"]
    for server_name, server_settings in servers.items():
        server_settings.setdefault("transport", "stdio")

    print(f"Found {len(servers)} MCP server(s): {list(servers.keys())}")
    return servers


# SECTION 4: CONNECT TO ALL MCP SERVERS AND COLLECT THEIR TOOLS
async def get_all_mcp_tools(servers: dict, exit_stack: AsyncExitStack) -> list:
    client = MultiServerMCPClient(servers)
    all_tools = []

    for server_name in servers:
        print(f"\nConnecting to MCP server: {server_name} ...")
        try:
            session = await exit_stack.enter_async_context(client.session(server_name))
            server_tools = await load_mcp_tools(session)

            print(f"  Connected. Tools found: {[t.name for t in server_tools]}")
            all_tools.extend(server_tools)

        except Exception as error:
            print(f"  FAILED to connect to '{server_name}': {error}")
            print(f"  (Skipping this server -- check its command/args/env in mcp.json.)")

    print(f"\nTotal tools loaded across all working servers: {len(all_tools)}")
    return all_tools


# SECTION 5: CREATE THE GEMINI LLM

def create_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# SECTION 6: GRAPH STATE

class GraphState(TypedDict, total=False):
    user_prompt: str     # what the user typed
    route: str           # "database" / "web_research" / "general"
    sql_query: str       # SQL written by generate_sql_node
    sql_result: str      # result returned by mcp_tool_node
    search_raw: str      # raw text returned by search_node
    search_clean: str    # sanitized text from compliance_node
    final_answer: str    # what we finally print to the user


def find_tool(tools, keywords):
    for tool in tools:
        name_lower = tool.name.lower()
        if any(keyword in name_lower for keyword in keywords):
            return tool
    return None


def extract_text_content(content) -> str:
    """Helper to cleanly extract text content whether Gemini returns a string or list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        extracted = []
        for block in content:
            if isinstance(block, dict):
                extracted.append(block.get("text", ""))
            elif hasattr(block, "text"):
                extracted.append(getattr(block, "text", ""))
            else:
                extracted.append(str(block))
        return "".join(extracted)
    return str(content)


# SECTION 7: ROUTER NODE

router_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a router. Read the user's request and reply with EXACTLY ONE WORD:\n"
     "- database      ONLY if they want to read/list/count/filter rows from the 'students' database table\n"
     "- web_research  ONLY if they give a short topic to look up on Wikipedia (NO URLs, NO browser/Playwright actions)\n"
     "- general       for browser/Playwright actions (open, browse, navigate, click, type, fill, screenshot), "
     "URLs, weather, news, questions about available tools, adding/updating records, small talk, or anything else\n"
     "Reply with ONLY that one word, nothing else."),
    ("human", "{user_prompt}"),
])


async def router_node(state: GraphState, *, llm) -> dict:
    chain = router_prompt | llm
    response = await chain.ainvoke({"user_prompt": state["user_prompt"]})

    raw_text = extract_text_content(response.content).strip().lower()
    route = raw_text.split()[0].strip(".,\"'`") if raw_text else "general"

    if route not in ("database", "web_research", "general"):
        route = "general"  # safe fallback if Gemini replies with something unexpected

    print(f"[router_node] Chose route: {route}")
    return {"route": route}


def route_decision(state: GraphState) -> str:
    return state["route"]


# SECTION 8: COMPONENT 1 -- MULTI-DATABASE QUERY AGENT
sql_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Write ONE SQL SELECT statement for a table named 'students' with "
     "columns (id, name, grade). Reply with ONLY the SQL statement -- "
     "no explanation, no markdown formatting."),
    ("human", "{user_prompt}"),
])


async def generate_sql_node(state: GraphState, *, llm) -> dict:
    chain = sql_prompt | llm
    response = await chain.ainvoke({"user_prompt": state["user_prompt"]})
    raw_text = extract_text_content(response.content)
    sql_query = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE).strip()
    print(f"[generate_sql_node] Generated SQL: {sql_query}")
    return {"sql_query": sql_query}


async def mcp_tool_node(state: GraphState, *, tools) -> dict:
    sql_tool = find_tool(tools, ["sql", "mysql", "query", "run_sql_query"])
    if sql_tool is None:
        return {"final_answer": "No SQL/MySQL MCP tool was found -- check mcp.json."}

    result = None
    called = False
    for arg_name in ("query", "sql", "statement"):
        try:
            result = await sql_tool.ainvoke({arg_name: state["sql_query"]})
            called = True
            break
        except Exception:
            result = None

    if not called:
        result = "Could not call the SQL tool -- check its expected argument name."

    print(f"[mcp_tool_node] Result: {result}")
    return {"sql_result": str(result), "final_answer": str(result)}


# SECTION 9: COMPONENT 2 -- ENTERPRISE GUARDRAILED WEB RESEARCHER
async def search_node(state: GraphState, *, tools) -> dict:
    url_match = re.search(r"https?://\S+", state["user_prompt"])
    if url_match:
        search_tool = find_tool(tools, ["fetch_webpage", "fetch"])
        arg_name = "url"
        payload = url_match.group(0).rstrip(".,);")
    else:
        search_tool = find_tool(tools, ["search", "brave", "web"])
        arg_name = "query"
        payload = state["user_prompt"]

    if search_tool is None:
        return {"search_raw": "No Fetch/Brave/Search MCP tool was found -- check mcp.json."}

    print(f"[search_node] Tool: {search_tool.name} | {arg_name}: {payload!r}")
    try:
        result = await search_tool.ainvoke({arg_name: payload})
    except Exception as error:
        result = f"Could not call '{search_tool.name}': {error}"

    print(f"[search_node] Raw result length: {len(str(result))} characters")
    return {"search_raw": str(result)}


compliance_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a compliance checker. Read the TEXT below and remove or mask:\n"
     "- any personal data (emails, phone numbers, addresses)\n"
     "- anything that looks like a policy violation\n"
     "- anything that looks made up / not actually present in the text "
     "(possible hallucination)\n"
     "Return ONLY the cleaned, safe version of the text."),
    ("human", "{search_raw}"),
])


async def compliance_node(state: GraphState, *, llm) -> dict:
    chain = compliance_prompt | llm
    response = await chain.ainvoke({"search_raw": state["search_raw"]})
    clean_text = extract_text_content(response.content).strip()
    print("[compliance_node] Text checked and sanitized.")
    return {"search_clean": clean_text}


summarizer_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user's question clearly and briefly using ONLY the sanitized web content below."),
    ("human", "Question: {user_prompt}\n\nWeb content:\n{search_clean}"),
])


async def summarizer_node(state: GraphState, *, llm) -> dict:
    chain = summarizer_prompt | llm
    response = await chain.ainvoke({
        "user_prompt": state["user_prompt"],
        "search_clean": state["search_clean"],
    })
    final_answer = extract_text_content(response.content).strip()
    print("[summarizer_node] Final answer ready.")
    return {"final_answer": final_answer}


# SECTION 10: GENERAL FALLBACK NODE
async def general_node(state: GraphState, *, agent) -> dict:
    result = await agent.ainvoke({"messages": [("user", state["user_prompt"])]})
    final_message = result["messages"][-1]
    content = extract_text_content(final_message.content)
    return {"final_answer": content}


# SECTION 11: BUILD THE GRAPH
def build_graph(llm, tools, general_agent):
    graph = StateGraph(GraphState)

    graph.add_node("router", functools.partial(router_node, llm=llm))
    graph.add_node("generate_sql", functools.partial(generate_sql_node, llm=llm))
    graph.add_node("mcp_tool", functools.partial(mcp_tool_node, tools=tools))
    graph.add_node("search", functools.partial(search_node, tools=tools))
    graph.add_node("compliance", functools.partial(compliance_node, llm=llm))
    graph.add_node("summarizer", functools.partial(summarizer_node, llm=llm))
    graph.add_node("general", functools.partial(general_node, agent=general_agent))

    graph.add_edge(START, "router")

    graph.add_conditional_edges("router", route_decision, {
        "database": "generate_sql",
        "web_research": "search",
        "general": "general",
    })

    # Path 1: Multi-Database Query Agent
    graph.add_edge("generate_sql", "mcp_tool")
    graph.add_edge("mcp_tool", END)

    # Path 2: Enterprise Guardrailed Web Researcher
    graph.add_edge("search", "compliance")
    graph.add_edge("compliance", "summarizer")
    graph.add_edge("summarizer", END)

    # Path 3: General fallback
    graph.add_edge("general", END)

    return graph.compile()


# SECTION 12: SIMPLE CHAT LOOP

async def chat_loop(app):
    print("\n=========================================")
    print(" LangGraph Multi-Agent MCP Router is ready!")
    print(" Type your question below (or 'exit' to quit)")
    print("=========================================\n")

    while True:
        user_prompt = await asyncio.to_thread(input, "You: ")
        if user_prompt.strip().lower() in ("exit", "quit"):
            print("Thanks for the interaction, bye!")
            break

        result = await app.ainvoke({"user_prompt": user_prompt})
        answer = result.get("final_answer", "(no answer produced)")
        print(f"Agent: {answer}\n")


# SECTION 13: MAIN ENTRY POINT

async def main():
    servers = load_mcp_config(MCP_CONFIG_PATH)
    llm = create_llm()

    async with AsyncExitStack() as exit_stack:
        tools = await get_all_mcp_tools(servers, exit_stack)
        general_agent = create_agent(llm, tools)   # fallback agent for Path 3
        app = build_graph(llm, tools, general_agent)
        await chat_loop(app)


if __name__ == "__main__":
    asyncio.run(main())
