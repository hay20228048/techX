# exercise6_product_review.py

"""
Exercise #6: Product Review Sentiment & Recommendation Engine
Goal:
Analyze product reviews, extract insights, detect issues,
generate personalized responses, and recommend follow-up actions.
"""

from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.6)

# ------------------------------------------------------------------
# 1. STATE CLASS
# ------------------------------------------------------------------
class ReviewState(TypedDict):
    # Input
    review_text: str
    product_name: str
    reviewer_name: str

    # Analysis
    sentiment: str
    sentiment_scores: Dict[str, float]
    predicted_rating: float
    key_themes: List[str]

    # Insights
    pros: List[str]
    cons: List[str]

    # Issues
    product_issues: List[Dict[str, str]]  # e.g., {"issue": "battery", "severity": "Critical"}

    # Response & Actions
    personalized_response: str
    recommended_actions: List[str]

    # Validation
    validation_status: str
    confidence_score: float


# ------------------------------------------------------------------
# 2. NODES
# ------------------------------------------------------------------

def analyze_sentiment(state: ReviewState) -> Dict:
    """Analyze sentiment and return breakdown percentages."""
    text = state["review_text"]
    prompt = f"""
    Analyze the sentiment of this product review and return a JSON with:
    sentiment (Positive/Negative/Neutral/Mixed),
    sentiment_scores (percentages),
    predicted_rating (1–5),
    and key_themes (list).

    Review: "{text}"
    JSON:
    """
    response = llm.invoke(prompt).content
    # Simulate mock output (in class, can use real JSON parsing)
    return {
        "sentiment": "Mixed",
        "sentiment_scores": {"Positive": 0.6, "Negative": 0.4},
        "predicted_rating": 3.5,
        "key_themes": ["battery life", "build quality", "customer service"],
    }


def extract_insights(state: ReviewState) -> Dict:
    """Extract pros, cons, and deeper insights."""
    text = state["review_text"]
    prompt = f"""
    From this review, extract:
    - Pros (list)
    - Cons (list)
    Review: "{text}"
    JSON:
    """
    response = llm.invoke(prompt).content
    # Mocked output for demonstration
    return {
        "pros": ["Excellent build quality", "Beautiful design"],
        "cons": ["Poor battery life", "Unresponsive customer support"],
    }


def identify_issues(state: ReviewState) -> Dict:
    """Identify key product issues and severity."""
    cons = state.get("cons", [])
    issues = []
    for con in cons:
        if "battery" in con.lower():
            issues.append({"issue": "Battery performance", "severity": "Critical"})
        elif "support" in con.lower():
            issues.append({"issue": "Customer service response", "severity": "Moderate"})
    return {"product_issues": issues}


def generate_response(state: ReviewState) -> Dict:
    """Generate personalized reply addressing customer concerns."""
    prompt = f"""
    Write a personalized and empathetic reply to {state['reviewer_name']} for their review of {state['product_name']}.
    Mention appreciation for the positives and address the concerns politely.
    Review Summary:
    Sentiment: {state['sentiment']}
    Pros: {state['pros']}
    Cons: {state['cons']}
    """
    response = llm.invoke(prompt).content
    return {"personalized_response": response}


def determine_actions(state: ReviewState) -> Dict:
    """Recommend next actions based on sentiment and identified issues."""
    sentiment = state["sentiment"]
    issues = state.get("product_issues", [])
    actions = []

    if any(i["severity"] == "Critical" for i in issues):
        actions.append("Escalate to Product Team: Critical issue found")
    if sentiment == "Negative":
        actions.append("Offer: 15% discount or refund option")
    elif sentiment == "Positive":
        actions.append("Send thank you note and loyalty reward")
    else:
        actions.append("Monitor and follow-up on customer satisfaction")

    return {"recommended_actions": actions}


def validate_workflow(state: ReviewState) -> Dict:
    """Final validation and confidence scoring."""
    # Simple mock scoring logic
    score = 0.8
    status = "APPROVED" if score > 0.75 else "NEEDS_REVIEW"
    return {"validation_status": status, "confidence_score": score}


# ------------------------------------------------------------------
# 3. GRAPH PIPELINE
# ------------------------------------------------------------------

graph = StateGraph(ReviewState)

graph.add_node("analyze", analyze_sentiment)
graph.add_node("extract", extract_insights)
graph.add_node("identify", identify_issues)
graph.add_node("generate", generate_response)
graph.add_node("determine", determine_actions)
graph.add_node("validate", validate_workflow)

# Define flow
graph.set_entry_point("analyze")
graph.add_edge("analyze", "extract")
graph.add_edge("extract", "identify")
graph.add_edge("identify", "generate")
graph.add_edge("generate", "determine")
graph.add_edge("determine", "validate")
graph.add_edge("validate", END)

app = graph.compile()


# ------------------------------------------------------------------
# 4. TEST CASES
# ------------------------------------------------------------------

if __name__ == "__main__":
    test_reviews = [
        {
            "review_text": "I love this phone! The camera is stunning, battery lasts all day. Worth every penny.",
            "product_name": "Pixel X",
            "reviewer_name": "Ali",
        },
        {
            "review_text": "Terrible battery, overheats after an hour. Support ignored my emails.",
            "product_name": "Pixel X",
            "reviewer_name": "Sara",
        },
        {
            "review_text": "Design is nice and sleek, but battery drains quickly. Service could improve.",
            "product_name": "Pixel X",
            "reviewer_name": "Omar",
        },
        {
            "review_text": "Works fine overall, nothing special but meets expectations for the price.",
            "product_name": "Pixel X",
            "reviewer_name": "Lina",
        },
    ]

    for i, review in enumerate(test_reviews, 1):
        print(f"\n===== Test Case #{i} =====")
        final_state = app.invoke(review)
        for key, value in final_state.items():
            print(f"{key}: {value}")
