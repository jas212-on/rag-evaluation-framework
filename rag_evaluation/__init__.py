"""Reusable, framework-light Ragas-style evaluation for any RAG pipeline."""

from .adapters import (
    CallableRAG,
    LangChainRAG,
    LangGraphRAG,
    RetrieverChainRAG,
    as_rag,
    normalize_response,
)
from .dataset import Dataset, load_questions, save_questions
from .metrics import (
    AnswerRelevance,
    BaseMetric,
    ContextRelevance,
    Faithfulness,
    default_metrics,
)
from .providers import build_context, get_embeddings, get_llm
from .reporting import EvalReport
from .runner import evaluate
from .types import EvalContext, EvalResult, EvalSample, RAGResponse, RAGSystem

__all__ = [
    "evaluate",
    "Dataset",
    "EvalReport",
    "EvalSample",
    "EvalResult",
    "EvalContext",
    "RAGResponse",
    "RAGSystem",
    "CallableRAG",
    "LangChainRAG",
    "LangGraphRAG",
    "RetrieverChainRAG",
    "as_rag",
    "normalize_response",
    "Faithfulness",
    "AnswerRelevance",
    "ContextRelevance",
    "BaseMetric",
    "default_metrics",
    "get_llm",
    "get_embeddings",
    "build_context",
    "save_questions",
    "load_questions",
]
