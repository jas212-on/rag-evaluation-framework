from __future__ import annotations

from typing import Any, Callable

from .types import RAGResponse, RAGSystem


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _as_context_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    contexts = []
    for item in value:
        if isinstance(item, str):
            contexts.append(item)
        elif hasattr(item, "page_content"):
            contexts.append(item.page_content)
        else:
            contexts.append(str(item))
    return contexts


def normalize_response(raw: Any) -> RAGResponse:
    """Convert whatever a pipeline returns into a ``RAGResponse``."""
    if isinstance(raw, RAGResponse):
        return raw
    if isinstance(raw, str):
        return RAGResponse(answer=raw)
    if hasattr(raw, "content"):  # LangChain BaseMessage
        return RAGResponse(answer=_extract_text(raw.content))
    if isinstance(raw, dict):
        answer = raw.get("answer", raw.get("generation", raw.get("response", "")))
        contexts = raw.get(
            "contexts",
            raw.get("retrieved_contexts", raw.get("documents", raw.get("context", []))),
        )
        metadata = raw.get("metadata", raw.get("sources", {}))
        return RAGResponse(
            answer=_extract_text(answer),
            contexts=_as_context_list(contexts),
            metadata=metadata if isinstance(metadata, dict) else {},
        )
    if hasattr(raw, "answer"):
        return RAGResponse(answer=str(raw.answer))
    raise TypeError(
        "RAG pipeline must return str, dict, RAGResponse, or an object with `.answer`."
    )


class CallableRAG:
    """Wrap any ``fn(question) -> str | dict | RAGResponse`` as a RAG system."""

    def __init__(self, fn: Callable[[str], Any]):
        self.fn = fn

    def query(self, question: str) -> RAGResponse:
        return normalize_response(self.fn(question))


class LangChainRAG:
    """Wrap a LangChain runnable/chain that accepts ``{input_key: question}``."""

    def __init__(self, chain, input_key: str = "question"):
        self.chain = chain
        self.input_key = input_key

    def query(self, question: str) -> RAGResponse:
        return normalize_response(self.chain.invoke({self.input_key: question}))


class RetrieverChainRAG:
    """Retriever + prompt + LLM, returning both the answer and retrieved chunks."""

    def __init__(self, retriever, llm, prompt):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt

    def query(self, question: str) -> RAGResponse:
        documents = self.retriever.invoke(question)
        contexts = _as_context_list(documents)
        message = (self.prompt | self.llm).invoke(
            {"context": "\n\n".join(contexts), "question": question}
        )
        return RAGResponse(answer=_extract_text(message.content), contexts=contexts)


class LangGraphRAG:
    """Wrap a compiled LangGraph app, reading answer/contexts from final state."""

    def __init__(
        self,
        app,
        input_builder: Callable[[str], dict] | None = None,
        answer_key: str = "generation",
        contexts_key: str = "documents",
    ):
        self.app = app
        self.input_builder = input_builder or (lambda question: {"question": question})
        self.answer_key = answer_key
        self.contexts_key = contexts_key

    def query(self, question: str) -> RAGResponse:
        state = self.app.invoke(self.input_builder(question))
        return normalize_response(
            {
                "answer": state.get(self.answer_key, ""),
                "contexts": state.get(self.contexts_key, []),
            }
        )


def as_rag(rag: Any) -> RAGSystem:
    """Accept a RAGSystem, a callable, or an object exposing ``.query``."""
    if isinstance(rag, RAGSystem):
        return rag
    if isinstance(rag, CallableRAG):
        return rag
    if callable(rag):
        return CallableRAG(rag)
    raise TypeError(
        "Pass a callable ``fn(question) -> dict`` or an object with a "
        "``.query(question)`` method."
    )
