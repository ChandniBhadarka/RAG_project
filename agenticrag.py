import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from groq import Groq

###Load groc api key

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

groq_client = Groq(api_key=GROQ_API_KEY)

### embedding - sbert 


from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
    


### sample doc 

sample_texts = [
    "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
    "RAG combines information retrieval with text generation to improve accuracy.",
    "Vector databases like FAISS enable fast similarity search on embeddings.",
    "Agentic systems can reason, plan, and act autonomously using LLMs."
]

documents = [Document(page_content=text) for text in sample_texts]

### VECTOR STORE (FAISS)

from langchain_community.vectorstores import FAISS

VECTOR_DB_PATH = "vectordb/faiss_index"

vectorstore = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

#### State Definition
class AgentState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    needs_retrieval: bool

### AGENT FUNCTIONS

def decide_retrieval(state: AgentState) -> AgentState:
    keywords = ["what", "how", "explain", "describe", "define"]
    needs_retrieval = any(k in state["question"].lower() for k in keywords)
    return {**state, "needs_retrieval": needs_retrieval}

def retrieve_documents(state: AgentState) -> AgentState:
    docs = retriever.invoke(state["question"])
    return {**state, "documents": docs}

def generate_answer(state: AgentState) -> AgentState:
    question = state["question"]
    docs = state.get("documents", [])

    if docs:
        context = "\n\n".join(doc.page_content for doc in docs)
        prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""
    else:
        prompt = question

    completion = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Answer strictly from context when provided."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = completion.choices[0].message.content
    return {**state, "answer": answer}

def should_retrieve(state: AgentState) -> str:
    return "retrieve" if state["needs_retrieval"] else "generate"

### BUILD LANGGRAPH

workflow = StateGraph(AgentState)

workflow.add_node("decide", decide_retrieval)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("generate", generate_answer)

workflow.set_entry_point("decide")

workflow.add_conditional_edges(
    "decide",
    should_retrieve,
    {
        "retrieve": "retrieve",
        "generate": "generate"
    }
)

workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()


### TEST FUNCTION
def ask_question(question: str):
    state = {
        "question": question,
        "documents": [],
        "answer": "",
        "needs_retrieval": False
    }
    return app.invoke(state)


### TEST RUN

result = ask_question("What is Sequential vs. Simultaneous Round?")
print("\nAnswer:\n", result["answer"])