from __future__ import annotations

import hashlib
import re
import time
from difflib import SequenceMatcher
from functools import lru_cache

from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pydantic import BaseModel

from embeddings import get_embeddings
from prompts import CONTEXT_COMPRESSION_PROMPT

from config import (
    COMPRESS_MIN_SCORE,
    COMPRESS_NEIGHBORS,
    COMPRESS_TOP_N,
    PINECONE_INDEX_NAME,
    RERANK_DENSE_KEEP,
    RERANK_K,
    RERANK_MODEL,
    RETRIEVE_K,
)

_embeddings = get_embeddings()
_vectorstore = PineconeVectorStore(
    index_name=PINECONE_INDEX_NAME, embedding=_embeddings
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _content_key(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _dedupe(documents: list[Document]) -> list[Document]:
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in documents:
        key = _content_key(doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique


def retrieve(question: str, k: int = RETRIEVE_K) -> list[Document]:
    """Stage 1: wide, cheap recall from the vector index."""
    return _dedupe(_vectorstore.similarity_search(question, k=k))


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank(
    question: str,
    documents: list[Document],
    top_n: int = RERANK_K,
    dense_keep: int = RERANK_DENSE_KEEP,
) -> list[Document]:
    """Cross-encoder rerank, keeping a few dense leaders for recall.

    A cross-encoder can demote a chunk that is topically correct but phrased
    differently from the question, so the top dense hits are kept as a safety
    net; compression filters them afterwards.
    """
    if not documents:
        return []
    scores = get_reranker().predict(
        [(question, doc.page_content) for doc in documents],
        batch_size=16,
        show_progress_bar=False,
    )
    ranked = sorted(
        zip(scores, documents), key=lambda pair: float(pair[0]), reverse=True
    )
    selected = [doc for _, doc in ranked[:top_n]]
    seen = {_content_key(doc.page_content) for doc in selected}
    for doc in documents[:dense_keep]:
        key = _content_key(doc.page_content)
        if key not in seen:
            seen.add(key)
            selected.append(doc)
    return selected


def _split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(text.strip())
        if sentence.strip()
    ]


def compress(
    question: str,
    documents: list[Document],
    top_n: int = COMPRESS_TOP_N,
    min_score: float = COMPRESS_MIN_SCORE,
    neighbors: int = COMPRESS_NEIGHBORS,
) -> list[Document]:
    """Keep only question-relevant sentences (plus optional neighbors).

    Sentences are scored with the same cross-encoder used for chunk reranking:
    it reasons about the pair directly, which handles phrasings that embedding
    similarity (and even chunk-level reranking) miss.
    """
    if not documents:
        return []

    records: list[tuple[int, str]] = []
    for doc_index, doc in enumerate(documents):
        for sentence in _split_sentences(doc.page_content):
            if len(sentence.split()) >= 3:
                records.append((doc_index, sentence))

    if len(records) <= top_n:
        return documents

    scores = get_reranker().predict(
        [(question, sentence) for _, sentence in records],
        batch_size=32,
        show_progress_bar=False,
    )
    order = sorted(
        range(len(records)), key=lambda i: float(scores[i]), reverse=True
    )
    kept: list[int] = []
    for index in order:
        if len(kept) >= top_n:
            break
        if float(scores[index]) >= min_score:
            kept.append(index)
    if not kept:
        kept = order[:top_n]

    if neighbors > 0:
        positions_by_doc: dict[int, list[int]] = {}
        for index, (doc_index, _) in enumerate(records):
            positions_by_doc.setdefault(doc_index, []).append(index)
        expanded = set(kept)
        for doc_index, indices in positions_by_doc.items():
            positions = {index: position for position, index in enumerate(indices)}
            for index in kept:
                if records[index][0] != doc_index:
                    continue
                position = positions[index]
                start = max(0, position - neighbors)
                stop = min(len(indices), position + neighbors + 1)
                expanded.update(indices[start:stop])
        kept = sorted(expanded)
    else:
        kept = sorted(kept)

    sentences_by_doc: dict[int, list[str]] = {}
    for index in kept:
        doc_index, sentence = records[index]
        sentences_by_doc.setdefault(doc_index, []).append(sentence)

    return [
        Document(
            page_content=" ".join(sentences),
            metadata=dict(documents[doc_index].metadata),
        )
        for doc_index, sentences in sentences_by_doc.items()
    ]


class _SentenceList(BaseModel):
    sentences: list[str]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def compress_llm(
    question: str,
    documents: list[Document],
    llm,
    max_retries: int = 4,
) -> list[Document]:
    """LLM context compression: keep only sentences needed to answer."""
    if not documents:
        return []

    context = "\n\n".join(doc.page_content for doc in documents)
    extractor = llm.with_structured_output(_SentenceList)
    for attempt in range(max_retries):
        try:
            result = (CONTEXT_COMPRESSION_PROMPT | extractor).invoke(
                {"question": question, "context": context}
            )
            break
        except Exception as error:
            text = str(error)
            rate_limited = "429" in text or "RESOURCE_EXHAUSTED" in text
            if not rate_limited or attempt == max_retries - 1:
                raise
            time.sleep(20 * (attempt + 1))

    sentences = [sentence.strip() for sentence in result.sentences if sentence.strip()]
    if not sentences:
        return documents

    normalized_docs = [_normalize(doc.page_content) for doc in documents]
    grouped: dict[int, list[str]] = {}
    for sentence in sentences:
        key = _normalize(sentence)
        match = next(
            (i for i, text in enumerate(normalized_docs) if key and key in text),
            None,
        )
        if match is None:
            match = max(
                range(len(documents)),
                key=lambda i: SequenceMatcher(None, key, normalized_docs[i]).ratio(),
            )
        grouped.setdefault(match, []).append(sentence)

    return [
        Document(
            page_content=" ".join(items),
            metadata=dict(documents[doc_index].metadata),
        )
        for doc_index, items in grouped.items()
    ]
