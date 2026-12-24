# SECTION 1: IMPORTS
# Everything we need to (a) read files, (b) talk to Gemini,
# (c) talk to MCP servers, and (d) build the LangGraph agent.
 
import os
import json
import asyncio
from contextlib import AsyncExitStack
from dotenv import load_dotenv
load_dotenv()

 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
# from langgraph.prebuilt import create_react_agent
from langchain.agents import create_agent
 
# SECTION 2: CONFIGURATION
# Put your Gemini API key here, and tell the script where your
# mcp.json file lives (it should be in the SAME folder as this
# script by default -- change the path below if it is somewhere else).
 
 
# --- Your Gemini API key -------------------------------------------------
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY
 
# --- Path to your MCP config file ---------------------------------------
# This assumes mcp.json sits in the SAME folder as this .py file.
MCP_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp.json")
 
# SECTION 3: LOAD THE MCP SERVER LIST FROM YOUR LOCAL mcp.json FILE
def load_mcp_config(path: str) -> dict:
   print(f"Reading MCP server list from: {path}")
 
   with open(path, "r", encoding="utf-8") as f:
       raw_config = json.load(f)
 
   servers = raw_config["mcpServers"]
 
   # Add the missing "transport" key to every server entry.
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
           print(f"  (Skipping this server. Common causes: the command/path "
                 f"is wrong, or -- for the Langflow/mcp-proxy server -- the "
                 f"local Langflow app is not currently running.)")
 
   print(f"\nTotal tools loaded across all working servers: {len(all_tools)}")
   return all_tools
 
# SECTION 5: CREATE THE GEMINI LLM
def create_llm() -> ChatGoogleGenerativeAI:
   return ChatGoogleGenerativeAI(
       model="gemini-3.5-flash",   
       temperature=0,
   )
 
 
# SECTION 6: BUILD THE LANGGRAPH AGENT
 
def build_agent(llm, tools):
   agent = create_agent(llm, tools)
   return agent
 
 
# SECTION 7: SIMPLE CHAT LOOP
# Type a prompt, the agent decides which MCP tool (if any) fits best,
# calls it, and prints the final answer. Type "exit" to quit.
async def chat_loop(agent):
   print("\n=========================================")
   print(" LangGraph + MCP Tool Selector is ready!")
   print(" Type your question below (or 'exit' to quit)")
  
   print("=========================================\n")
 
   while True:
       user_prompt = input("You: ")
       if user_prompt.strip().lower() == "exit":
           print("Goodbye!")
           break
 
       result = await agent.ainvoke({"messages": [("user", user_prompt)]})
 
       # The final answer is the last message in the returned list.
       final_message = result["messages"][-1]
       print(f"\nAgent: {final_message.content}\n")
 
# SECTION 8: MAIN ENTRY POINT
async def main():
   servers = load_mcp_config(MCP_CONFIG_PATH)      # Step 1: read mcp.json
   llm = create_llm()                               # Step 2: create Gemini LLM
 
   # Everything inside this "async with" block keeps all MCP server
   # sessions ALIVE (browser included) until the block ends -- which
   # only happens when the chat loop finishes (you type "exit").
   async with AsyncExitStack() as exit_stack:
       tools = await get_all_mcp_tools(servers, exit_stack)  # Step 3: collect tools
       agent = build_agent(llm, tools)                        # Step 4: build agent
       await chat_loop(agent)                                 # Step 5: chat with it
   # <-- sessions (and the Playwright browser) close automatically here
 
if __name__ == "__main__":
   asyncio.run(main())
