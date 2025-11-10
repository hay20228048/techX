#START → classify_category → analyze_sentiment → assign_priority → END
# excercise2_email_classifier.py


#Each Node update the state:
#{    "email_text": str,
#    "category": str,
#    "sentiment": str,
#    "priority": str}

 

from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage   

# -----------------------
# 1️⃣ Define the EmailState
# -----------------------

#Defines the structure of the data shared between nodes.
class EmailState(TypedDict):
    email_text: str
    category: Optional[str]
    sentiment: Optional[str]
    priority: Optional[str]

# -----------------------
# 2️⃣ Initialize LLM
# -----------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# -----------------------
# 3️⃣ Nodes
# -----------------------

# Classify the email category :Uses LLM to label the email type.
def classify_category(state: EmailState) -> dict:
    email = state["email_text"]
    prompt = f"""Classify the following email into one of these categories:
    [Work, Personal, Spam, Newsletter].
    Email: {email}
    Return only the category name."""
    
    category = llm.invoke(prompt).content.strip()
    return {"category": category}

# Analyze sentiment
def analyze_sentiment(state: EmailState) -> dict:
    email = state["email_text"]
    prompt = f"""Analyze the sentiment of this email as Positive, Negative, or Neutral:
    {email}
    Return only one word."""
    
    sentiment = llm.invoke(prompt).content.strip()
    return {"sentiment": sentiment}

# Assign a priority based on category and sentiment
def assign_priority(state: EmailState) -> dict:
    category = state.get("category", "")
    sentiment = state.get("sentiment", "")
    
    if category == "Work" and sentiment == "Negative":
        priority = "High"
    elif category == "Work":
        priority = "Medium"
    elif category in ["Spam", "Newsletter"]:
        priority = "Low"
    else:
        priority = "Normal"
    
    return {"priority": priority}

# -----------------------
# 4️⃣ Build Linear Graph
# -----------------------
graph = StateGraph(EmailState)

graph.add_node("classify_category", classify_category)
graph.add_node("analyze_sentiment", analyze_sentiment)
graph.add_node("assign_priority", assign_priority)

graph.add_edge(START, "classify_category")
graph.add_edge("classify_category", "analyze_sentiment")
graph.add_edge("analyze_sentiment", "assign_priority")
graph.add_edge("assign_priority", END)

app = graph.compile()

# -----------------------
# 5️⃣ Test Example
# -----------------------
test_email = """Hi team, please note that the meeting has been postponed until tomorrow.
Sorry for the short notice, and thank you for your flexibility."""

result = app.invoke({"email_text": test_email})

print(result)
print("Classified Email Details:")
print("Email Text:", result["email_text"])
print("Category:", result["category"])  # Expected: "Work"
print("Sentiment:",result["sentiment"])  # Expected: "Neutral"
print("Priority:",result["priority"])   # Expected: "Medium"
    