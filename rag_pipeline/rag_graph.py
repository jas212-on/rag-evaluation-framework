from typing import TypedDict, List, Union
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph, END
from config import PINECONE_INDEX_NAME, EMBEDDING_MODEL, GEMINI_MODEL, TOP_K
from prompts import RAG_GENERATION_PROMPT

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
    documents: List[Document]
    generation: str

llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
vectorstore = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

def retrieve(state: GraphState):
    docs = retriever.invoke(state["question"])
    return {"documents": docs}

def generate(state: GraphState):
    context = "\n\n".join([d.page_content for d in state["documents"]])
    generation = (RAG_GENERATION_PROMPT | llm).invoke({
        "context": context,
        "question": state["question"]
    })
    return {"generation": _extract_text(generation.content)}

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

def run_with_context(question: str):
    result = app.invoke({"question": question, "documents": [], "generation": ""})
    documents = result.get("documents", [])
    return {
        "question": question,
        "answer": result.get("generation", "No answer generated."),
        "contexts": [d.page_content for d in documents],
        "sources": [d.metadata for d in documents],
    }

def run(question: str):
    return run_with_context(question)["answer"]
