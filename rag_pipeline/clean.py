from __future__ import annotations

import re
from collections import Counter

from langchain_core.documents import Document

_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
_ROMAN = re.compile(r"^[ivxlcdm]{1,7}$", re.IGNORECASE)


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def clean_text(text: str) -> str:
    """Repair PDF artifacts: soft hyphens and words split across lines."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return text


def clean_documents(
    documents: list[Document], min_repeat_ratio: float = 0.25
) -> list[Document]:
    """Drop repeated headers/footers, page numbers and empty pages.

    Lines that recur across many pages (short ones) are treated as running
    headers/footers, which keeps the similarity denominators free of noise.
    """
    pages = [clean_text(doc.page_content).splitlines() for doc in documents]
    counts: Counter[str] = Counter()
    for lines in pages:
        for line in lines:
            normalized = _normalize_line(line).lower()
            if normalized:
                counts[normalized] += 1

    min_pages = max(3, int(len(pages) * min_repeat_ratio))
    repeated = {
        text for text, count in counts.items() if count >= min_pages and len(text) < 80
    }

    cleaned: list[Document] = []
    for doc, lines in zip(documents, pages):
        kept: list[str] = []
        for line in lines:
            normalized = _normalize_line(line)
            if not normalized:
                continue
            lowered = normalized.lower()
            if lowered in repeated:
                continue
            if _PAGE_NUMBER.fullmatch(lowered) or _ROMAN.fullmatch(lowered):
                continue
            kept.append(normalized)
        body = re.sub(r"\s+", " ", " ".join(kept)).strip()
        if body:
            cleaned.append(
                Document(page_content=body, metadata=dict(doc.metadata))
            )
    return cleaned
