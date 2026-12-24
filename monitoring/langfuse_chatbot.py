import os
from typing import Dict, List
from dotenv import load_dotenv
load_dotenv()


from langgraph.graph import StateGraph, START, END
from langchain_ollama import OllamaLLM
from langfuse import get_client
from langfuse.langchain import CallbackHandler

# STEP 1: SET UP ENVIRONMENT VARIABLES
os.environ.setdefault("LANGFUSE_SECRET_KEY", os.getenv("LANGFUSE_SECRET_KEY", ""))
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", os.getenv("LANGFUSE_PUBLIC_KEY", ""))
os.environ.setdefault("LANGFUSE_HOST", os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))

# INITIALIZE LANGFUSE CLIENT & HANDLER
langfuse = get_client()
langfuse_handler = CallbackHandler()

if langfuse.auth_check():
    print("[Langfuse] Connected successfully — traces will be recorded.\n")
else:
    print("[Langfuse] WARNING: could not authenticate. Check your keys/host.\n")


# STEP 2: INITIALIZE THE MODEL
llm = OllamaLLM(model="gemma3:1b")

SYSTEM_PROMPT = "You are a customer support agent. Help customers using your own knowledge."


# STEP 3: DEFINE STATE
class SupportState(Dict):
    chat_history: List[Dict[str, str]]


# STEP 4: DEFINE NODE FUNCTION
def support_agent(state: SupportState):
    response = llm.invoke(state["chat_history"])
    state["chat_history"].append({"role": "assistant", "content": response})
    return {"chat_history": state["chat_history"]}


# STEP 5: BUILD THE GRAPH
# START -> agent -> END
builder = StateGraph(SupportState)
builder.add_node("agent", support_agent)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

support_bot = builder.compile()


# STEP 6: CHAT LOOP
if __name__ == "__main__":
    print("--- Customer Support Chat (with Langfuse tracing ON) ---")
    print(f"View traces at: {os.environ['LANGFUSE_HOST']}\n")

    while True:
        user_input = input("Customer: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        state = {
            "chat_history": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_input}
            ]
        }

        result = support_bot.invoke(state, config={"callbacks": [langfuse_handler]})
        print("Agent:", result["chat_history"][-1]["content"])

    langfuse.flush()
