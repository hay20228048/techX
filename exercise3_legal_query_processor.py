from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# -----------------------
# 1️⃣ Define LegalState
# -----------------------
class LegalState(TypedDict):
    query: str
    topic: Optional[Literal["civil", "criminal", "admin"]]
    key_terms: Optional[str]
    advice: Optional[str]

# -----------------------
# 2️⃣ Initialize LLM
# -----------------------
#llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


llm = ChatOpenAI(
    model="mistralai/Mistral-7B-Instruct-v0.2",  
    api_key="3f761028289b0e5b2a9b2a04ea330406869e1d6bff244f07a821047788e96fa4",
    base_url="http://144.76.67.79:8000/v1",
    temperature=0.7
)

# -----------------------
# 3️⃣ Node 1: Classify Topic
# -----------------------
def classify_topic(state: LegalState) -> dict:
    query = state["query"]
    prompt = f"""
    You are a legal assistant specialized in Jordanian law.
    Classify the following query into one of: civil, criminal, or admin (administrative) law.
    Query: {query}
    Return only one word: civil, criminal, or admin.
    """
    topic = llm.invoke(prompt).content.strip().lower()
    return {"topic": topic}

# -----------------------
# 4️⃣ Node 2: Extract Key Terms
# -----------------------
def extract_terms(state: LegalState) -> dict:
    query = state["query"]
    topic = state["topic"]
    prompt = f"""
    Extract the most important 2–4 key legal terms from this {topic} law question:
    "{query}"
    Return a comma-separated list of key terms only.
    """
    key_terms = llm.invoke(prompt).content.strip()
    return {"key_terms": key_terms}

# -----------------------
# 5️⃣ Node 3: Generate Advice
# -----------------------
def generate_advice(state: LegalState) -> dict:
    query = state["query"]
    topic = state["topic"]
    key_terms = state["key_terms"]

    prompt = f"""
    You are a Jordanian legal advisor.
    Provide short, simple advice for this {topic} law query.
    Focus on the key terms: {key_terms}.
    Query: {query}
    """
    advice = llm.invoke(prompt).content.strip()
    return {"advice": advice}

# -----------------------
# 6️⃣ Build the Graph
# -----------------------
graph = StateGraph(LegalState)

graph.add_node("classify", classify_topic)
graph.add_node("extract", extract_terms)
graph.add_node("advice", generate_advice)

graph.add_edge(START, "classify")
graph.add_edge("classify", "extract")
graph.add_edge("extract", "advice")
graph.add_edge("advice", END)

app = graph.compile()

# -----------------------
# 7️⃣ Test Example
# -----------------------
test_query = "What is Jordan's law on divorce?"

result = app.invoke({"query": test_query})

print(result)
