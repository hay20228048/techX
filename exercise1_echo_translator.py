# exercise1_echo_translator.py
from typing import List 
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1️⃣ First node: Uppercase the last user message
def echo_upper(state: MessagesState) -> dict:
    last_msg = state["messages"][-1].content
    upper_text = last_msg.upper()
    return {"messages": [AIMessage(content=upper_text)]}

# 2️⃣ Second node: Ask LLM to rephrase politely
def call_llm(state: MessagesState) -> dict:
    last_ai_msg = state["messages"][-1].content
    prompt = f"Make this polite: {last_ai_msg}"
    response = llm.invoke(prompt)
    return {"messages": [AIMessage(content=response.content)]}

# 3️⃣ Build linear graph
graph = StateGraph(MessagesState)

graph.add_node("echo", echo_upper)
graph.add_node("llm", call_llm)

graph.add_edge(START, "echo")
graph.add_edge("echo", "llm")
graph.add_edge("llm", END)

# 4️⃣ Compile graph
app = graph.compile()

# 5️⃣ Test run
result = app.invoke({"messages": ["hello"]})
for msg in result["messages"]:
    print(msg.type, ":", msg.content)

