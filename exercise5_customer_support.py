#exercise5_customer_support.py

# Multi-Step Customer Support Ticket Analyzer
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI

from langchain_core.messages import HumanMessage, SystemMessage

# Initialize the Ollama model
llm_ollama = ChatOllama(model='llama3.2:1b')

llm = ChatOpenAI(
    model="mistralai/Mistral-7B-Instruct-v0.2",  
    api_key="3f761028289b0e5b2a9b2a04ea330406869e1d6bff244f07a821047788e96fa4",
    base_url="http://144.76.67.79:8000/v1",
    temperature=0.7
)

# ============================================
# PART 1: STATE DEFINITION
# ============================================

class TicketState(TypedDict):
    """
    Custom state schema for our ticket processing pipeline.
    Each node will read from and write to this state.
    """
    ticket_text: str              # Original customer ticket
    classification: str           # Technical/Billing/Feature/General
    priority: str                 # High/Medium/Low
    issue_summary: str            # Extracted key issue
    response_draft: str           # AI-generated response
    quality_approved: bool        # Quality check result
    quality_feedback: str         # Reason for approval/rejection


# ============================================
# PART 2: NODE FUNCTIONS
# ============================================

def classify_ticket(state: TicketState) -> dict:
    """
    NODE 1: Classifies the ticket into categories.
    
    Purpose: Determines the type of support needed
    Input: ticket_text from state
    Output: Updates classification field
    """
    prompt = f"""Classify this customer support ticket into ONE category:
- Technical
- Billing
- Feature Request
- General

Ticket: {state['ticket_text']}

Respond with ONLY the category name, nothing else."""

    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    
    classification = response.content.strip()
    
    print(f"✓ Classification: {classification}")
    
    return {"classification": classification}


def extract_info(state: TicketState) -> dict:
    """
    NODE 2: Extracts priority and issue summary.
    
    Purpose: Identifies urgency and core problem
    Input: ticket_text and classification from state
    Output: Updates priority and issue_summary fields
    """
    prompt = f"""Analyze this {state['classification']} support ticket:

{state['ticket_text']}

Extract:
1. Priority (High/Medium/Low)
2. Issue Summary (one sentence)

Format your response as:
Priority: [priority]
Summary: [summary]"""

    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    
    # Parse the response
    lines = response.content.strip().split('\n')
    priority = lines[0].replace('Priority:', '').strip()
    issue_summary = lines[1].replace('Summary:', '').strip()
    
    print(f"✓ Priority: {priority}")
    print(f"✓ Issue Summary: {issue_summary}")
    
    return {
        "priority": priority,
        "issue_summary": issue_summary
    }


def generate_response(state: TicketState) -> dict:
    """
    NODE 3: Generates a customer response draft.
    
    Purpose: Creates appropriate reply based on classification and priority
    Input: All previous state fields
    Output: Updates response_draft field
    """
    prompt = f"""You are a customer support agent. Generate a professional response.

Ticket Type: {state['classification']}
Priority: {state['priority']}
Issue: {state['issue_summary']}
Original Ticket: {state['ticket_text']}

Write a helpful, empathetic response (2-3 sentences) that addresses their concern."""

    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    
    response_draft = response.content.strip()
    
    print(f"✓ Response Draft Generated")
    print(f"  Preview: {response_draft[:100]}...")
    
    return {"response_draft": response_draft}


def quality_check(state: TicketState) -> dict:
    """
    NODE 4: Reviews response quality.
    
    Purpose: Validates response is appropriate and helpful
    Input: response_draft and issue_summary from state
    Output: Updates quality_approved and quality_feedback fields
    """
    prompt = f"""Review this support response for quality:

Customer Issue: {state['issue_summary']}
Response Draft: {state['response_draft']}

Check if the response:
1. Addresses the customer's issue
2. Is professional and empathetic
3. Provides actionable help

Reply with:
APPROVED or REJECTED
Reason: [one sentence explanation]"""

    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    
    # Parse quality check
    result = response.content.strip()
    approved = "APPROVED" in result.upper()
    
    print(f"✓ Quality Check: {'APPROVED' if approved else 'REJECTED'}")
    print(f"  Feedback: {result}")
    
    return {
        "quality_approved": approved,
        "quality_feedback": result
    }


# ============================================
# PART 3: GRAPH CONSTRUCTION
# ============================================

# Create the graph with our custom state
graph = StateGraph(TicketState)

# Add all nodes
graph.add_node("classify", classify_ticket)
graph.add_node("extract", extract_info)
graph.add_node("generate", generate_response)
graph.add_node("quality_check", quality_check)

# Define the linear pipeline flow
graph.add_edge(START, "classify")
graph.add_edge("classify", "extract")
graph.add_edge("extract", "generate")
graph.add_edge("generate", "quality_check")
graph.add_edge("quality_check", END)

# Compile into executable app
app = graph.compile()


# ============================================
# PART 4: EXECUTION & TESTING
# ============================================

def process_ticket(ticket_text: str):
    """
    Helper function to process a ticket through the pipeline.
    """
    print("\n" + "="*60)
    print("PROCESSING TICKET")
    print("="*60)
    print(f"Input: {ticket_text}\n")
    
    # Run the pipeline
    initial_state = {"ticket_text": ticket_text}
    result = app.invoke(initial_state)
    
    # Display results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Classification: {result['classification']}")
    print(f"Priority: {result['priority']}")
    print(f"Issue Summary: {result['issue_summary']}")
    print(f"\nResponse Draft:\n{result['response_draft']}")
    print(f"\nQuality Check: {'✓ APPROVED' if result['quality_approved'] else '✗ REJECTED'}")
    print(f"Feedback: {result['quality_feedback']}")
    print("="*60 + "\n")
    
    return result


# ============================================
# TEST CASES
# ============================================

if __name__ == "__main__":
    # Test Case 1: Technical Issue
    ticket1 = """
    I'm getting a 'Connection Timeout' error when trying to access the database. 
    This is blocking our entire production team. Please help urgently!
    """
    
    # Test Case 2: Billing Question
    ticket2 = """
    Hi, I was charged twice for my monthly subscription. 
    Can you please check my account and issue a refund?
    """
    
    # Test Case 3: Feature Request
    ticket3 = """
    It would be great if your app supported dark mode. 
    Many users have been asking for this feature.
    """
    
    # Run all test cases
    result1 = process_ticket(ticket1)
    result2 = process_ticket(ticket2)
    result3 = process_ticket(ticket3)


    print(result3)