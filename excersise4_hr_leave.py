# excersise4_hr_leave.py

from typing import TypedDict, Optional, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# -----------------------
# 1️⃣ Define the HRState
# -----------------------
class HRState(TypedDict):
    request: str
    days: int
    balance: Optional[int]
    approved: Optional[bool]
    feedback: Optional[str]

# -----------------------
# 2️⃣ Initialize LLM (for human review simulation)
# -----------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# -----------------------
# 3️⃣ Node: Check Balance
# -----------------------
def check_balance(state: HRState) -> dict:
    """Mock checking remaining leave balance."""
    # Let's simulate a static balance (e.g., 3 days available)
    balance = 3
    approved = state["days"] <= balance
    return {"balance": balance, "approved": approved}

# -----------------------
# 4️⃣ Conditional Function
# -----------------------
def should_escalate(state: HRState) -> Literal["human", "approve"]:
    """If requested days exceed balance, escalate to human review."""
    if state["days"] > state["balance"]:
        return "human"
    return "approve"

# -----------------------
# 5️⃣ Node: Human Review (via LLM)
# -----------------------
def human_review(state: HRState) -> dict:
    request = state["request"]
    days = state["days"]
    balance = state["balance"]
    prompt = f"""
    A leave request needs review.
    Request: {request}
    Days requested: {days}
    Balance: {balance}
    Provide short feedback for HR.
    """
    feedback = llm.invoke(prompt).content.strip()
    return {"feedback": f"Escalated due to low balance: {feedback}", "approved": False}

# -----------------------
# 6️⃣ Node: Auto Approval
# -----------------------
def approve_request(state: HRState) -> dict:
    return {"feedback": "Leave approved automatically.", "approved": True}

# -----------------------
# 7️⃣ Build Graph
# -----------------------
graph = StateGraph(HRState)

graph.add_node("check", check_balance)
graph.add_node("human_review", human_review)
graph.add_node("approve", approve_request)

# Add conditional edge after "check"
graph.add_conditional_edges("check", should_escalate, {
    "human": "human_review",
    "approve": "approve"
})

graph.add_edge(START, "check")
graph.add_edge("human_review", END)
graph.add_edge("approve", END)

# Compile
app = graph.compile()


# -----------------------
# 8️⃣ Test Cases
# -----------------------

# Case 1: Low days (auto approve)
low_days = {"request": "Annual leave for vacation", "days": 2}
result1 = app.invoke(low_days)
print("✅ Low Days Case:")
print(result1, "\n")

# Case 2: High days (escalate)
high_days = {"request": "Medical leave for recovery", "days": 5}
result2 = app.invoke(high_days)
print("🚨 High Days Case:")
print(result2)
