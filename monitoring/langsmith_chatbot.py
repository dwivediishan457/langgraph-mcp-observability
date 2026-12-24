import os
from typing import Dict, List
from dotenv import load_dotenv
load_dotenv()


from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

# (1) Switch tracing ON
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "chatbot-demo")  # (3) Name shown in LangSmith UI


# Original script setup
# Use ChatOllama instead of OllamaLLM to natively support role-based message lists
llm = ChatOllama(model="qwen3:1.7b")

SYSTEM_PROMPT = "You are a customer support agent. Help customers using your own knowledge."


# STEP 3: DEFINE STATE
class SupportState(Dict):
    chat_history: List[Dict[str, str]]


# STEP 4: DEFINE NODE FUNCTION
def support_agent(state: SupportState):
    # Pass message history to LLM
    response = llm.invoke(state["chat_history"])
    
    # Return updated list without mutating state directly
    updated_history = list(state["chat_history"]) + [
        {"role": "assistant", "content": response.content}
    ]
    return {"chat_history": updated_history}


# STEP 5: BUILD THE GRAPH
# START -> agent -> END
builder = StateGraph(SupportState)
builder.add_node("agent", support_agent)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

support_bot = builder.compile()


# STEP 6: CHAT LOOP

if __name__ == "__main__":
    print("--- Customer Support Chat (with LangSmith tracing ON) ---")
    print("Every message you send below will now also appear as a")
    print("trace at: https://smith.langchain.com  (project: "
          f"{os.environ['LANGCHAIN_PROJECT']})\n")

    # Maintain running state outside loop so history persists across turns
    current_state: SupportState = {
        "chat_history": [{"role": "system", "content": SYSTEM_PROMPT}]
    }

    while True:
        user_input = input("Customer: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        # Append new input to persistent chat history
        current_state["chat_history"].append({"role": "user", "content": user_input})

        # Run graph turn
        current_state = support_bot.invoke(current_state)
        
        # Display response
        print("Agent:", current_state["chat_history"][-1]["content"])
