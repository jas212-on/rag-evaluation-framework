from __future__ import annotations

import os
import time
from typing import Callable, TypeVar

from .config import (
    EMBEDDING_MODEL,
    EVAL_MODEL,
    MAX_RETRIES,
    N_QUESTIONS,
    PROVIDER,
    REQUEST_DELAY,
)
from .types import EvalContext

T = TypeVar("T")


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0,
    **kwargs,
):
    """Build a LangChain chat model lazily so unused providers stay uninstalled."""
    provider = (provider or PROVIDER).lower()
    model = model or EVAL_MODEL

    if provider in ("google", "gemini", "google-genai"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, **kwargs
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, **kwargs)

    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Pass a LangChain chat model directly to evaluate() instead."
    )


def get_embeddings(
    provider: str | None = None,
    model: str | None = None,
    **kwargs,
):
    """Build a LangChain embeddings model lazily."""
    provider = (provider or PROVIDER).lower()
    model = model or EMBEDDING_MODEL

    if provider in ("google", "gemini", "google-genai"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model, **kwargs)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model, **kwargs)

    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Pass a LangChain embeddings model directly to evaluate() instead."
    )


def build_context(
    llm=None,
    embeddings=None,
    n_questions: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    embeddings_model: str | None = None,
) -> EvalContext:
    return EvalContext(
        llm=llm if llm is not None else get_llm(provider=provider, model=model),
        embeddings=(
            embeddings
            if embeddings is not None
            else get_embeddings(provider=provider, model=embeddings_model)
        ),
        n_questions=N_QUESTIONS if n_questions is None else n_questions,
    )


def is_rate_limit(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def call_with_retry(
    fn: Callable[[], T],
    delay: bool = True,
    request_delay: float | None = None,
    max_retries: int | None = None,
) -> T:
    """Run an LLM/embedding call, spacing requests and backing off on 429."""
    request_delay = REQUEST_DELAY if request_delay is None else request_delay
    max_retries = MAX_RETRIES if max_retries is None else max_retries

    for attempt in range(max_retries):
        try:
            result = fn()
            if delay and request_delay > 0:
                time.sleep(request_delay)
            return result
        except Exception as error:  # noqa: BLE001 - re-raised below
            if not is_rate_limit(error) or attempt == max_retries - 1:
                raise
            wait = max(request_delay, 15) * (attempt + 1)
            print(f"  rate limited, retrying in {wait:.0f}s...")
            time.sleep(wait)
    raise RuntimeError("unreachable")
