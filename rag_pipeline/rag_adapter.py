"""Adapter exposing this project's RAG pipeline to `rag_evaluation`.

Any pipeline can be evaluated the same way: expose a callable that takes a
question and returns ``{"answer": ..., "contexts": [...]}``.
"""

from rag_graph import run_with_context


def query(question: str) -> dict:
    return run_with_context(question)
