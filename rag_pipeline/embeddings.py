from __future__ import annotations

from functools import lru_cache
from typing import Any

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    LOCAL_EMBEDDING_MODEL,
    PINECONE_API_KEY,
    PINECONE_EMBEDDING_MODEL,
)

# BGE retrieval models want this prefix on queries, not on stored passages.
_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_embeddings() -> Any:
    """Build the LangChain embedder selected by EMBEDDING_PROVIDER.

    Ingestion and retrieval both call this so the indexed vectors and the
    query vector are produced by the same model.
    """
    provider = EMBEDDING_PROVIDER.lower()

    if provider == "local":
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings

        return HuggingFaceBgeEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL,
            query_instruction=_BGE_QUERY_INSTRUCTION,
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "pinecone":
        from langchain_pinecone import PineconeEmbeddings

        return PineconeEmbeddings(
            model=PINECONE_EMBEDDING_MODEL,
            pinecone_api_key=PINECONE_API_KEY,
        )

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER '{EMBEDDING_PROVIDER}'. "
        "Use 'local', 'pinecone', or 'gemini'."
    )
