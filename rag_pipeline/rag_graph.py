from typing import TypedDict, List, Union
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from config import GEMINI_MODEL, COMPRESS_SENTENCES, COMPRESS_MODE
from prompts import RAG_GENERATION_PROMPT
from retrieval import (
    retrieve as retrieve_documents,
    rerank as rerank_documents,
    compress as compress_documents,
    compress_llm,
)

def _extract_text(content: Union[str, List]) -> str:
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, dict) and "text" in c:
                parts.append(c["text"])
        return "\n".join(parts)
    return str(content)

class GraphState(TypedDict):
    question: str
    candidates: List[Document]
    documents: List[Document]
    generation: str

llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)

def retrieve_node(state: GraphState):
    return {"candidates": retrieve_documents(state["question"])}

def rerank_node(state: GraphState):
    return {
        "documents": rerank_documents(
            state["question"], state.get("candidates", [])
        )
    }

def compress_node(state: GraphState):
    if not COMPRESS_SENTENCES:
        return {"documents": state.get("documents", [])}
    if COMPRESS_MODE.lower() == "llm":
        return {
            "documents": compress_llm(
                state["question"], state.get("documents", []), llm
            )
        }
    return {
        "documents": compress_documents(
            state["question"], state.get("documents", [])
        )
    }

def generate(state: GraphState):
    context = "\n\n".join([d.page_content for d in state["documents"]])
    generation = (RAG_GENERATION_PROMPT | llm).invoke({
        "context": context,
        "question": state["question"]
    })
    return {"generation": _extract_text(generation.content)}

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rerank", rerank_node)
workflow.add_node("compress", compress_node)
workflow.add_node("generate", generate)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "rerank")
workflow.add_edge("rerank", "compress")
workflow.add_edge("compress", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

def run_with_context(question: str):
    result = app.invoke({
        "question": question,
        "candidates": [],
        "documents": [],
        "generation": "",
    })
    documents = result.get("documents", [])
    return {
        "question": question,
        "answer": result.get("generation", "No answer generated."),
        "contexts": [d.page_content for d in documents],
        "sources": [d.metadata for d in documents],
    }

def run(question: str):
    return run_with_context(question)["answer"]
