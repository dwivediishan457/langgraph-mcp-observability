import os
import logging
import mlflow
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()


# Suppress background logging to prevent terminal clutter
logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# MLflow tracking configuration
mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("ML Flow chatBot")

# Enable trace logging explicitly
mlflow.langchain.autolog(log_traces=True, silent=True)

# Google API Key setup
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")

# Initialize model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)

SYSTEM_PROMPT = "You are a helpful assistant respond the user in a funny way using your knowledge"

# State schema definition using TypedDict
class SupportState(TypedDict):
    chat_history: List[dict]

def support_agent(state: SupportState):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["chat_history"]
    response = llm.invoke(messages)
    
    # Extract clean text string
    if isinstance(response.content, list):
        text_content = "".join([part.get("text", "") for part in response.content if isinstance(part, dict)])
    else:
        text_content = str(response.content)
        
    return {"chat_history": state["chat_history"] + [{"role": "assistant", "content": text_content}]}

# Build and compile graph
graph = StateGraph(SupportState)
graph.add_node("support_agent", support_agent)
graph.add_edge(START, "support_agent")
graph.add_edge("support_agent", END)

app = graph.compile()

# Interactive terminal chat loop
if __name__ == "__main__":
    state = {"chat_history": []}
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        state["chat_history"].append({"role": "user", "content": user_input})
        state = app.invoke(state)
        print("\nBot:", state["chat_history"][-1]["content"], "\n")
