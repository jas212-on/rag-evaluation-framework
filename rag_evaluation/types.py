from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class RAGResponse:
    """Normalized output of any RAG pipeline."""

    answer: str
    contexts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSample:
    """One evaluation input.

    ``answer``/``contexts`` may be pre-filled to evaluate saved RAG outputs
    offline; when ``answer`` is ``None`` the pipeline is queried at run time.
    """

    question: str
    answer: str | None = None
    contexts: list[str] | None = None
    ground_truth: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalContext:
    """Shared LLM/embedding dependencies handed to metrics by the runner."""

    llm: Any
    embeddings: Any
    n_questions: int = 3


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    scores: dict[str, float | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RAGSystem(Protocol):
    """Minimal interface a RAG pipeline must implement."""

    def query(self, question: str) -> Any:
        ...
