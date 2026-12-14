from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .config import QUESTIONS_FILE
from .types import EvalSample

_QUESTION_KEYS = ("question", "user_input", "input", "query")
_ANSWER_KEYS = ("answer", "response", "generation", "output")
_CONTEXT_KEYS = ("contexts", "retrieved_contexts", "context", "documents")
_GROUND_TRUTH_KEYS = ("ground_truth", "reference", "reference_answer")


def _pick(row: dict, keys: tuple[str, ...], default=None):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def _as_contexts(value) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return [value]
        value = parsed
    if isinstance(value, (list, tuple)):
        return [
            item if isinstance(item, str) else getattr(item, "page_content", str(item))
            for item in value
        ]
    return [str(value)]


def _sample_from_mapping(row: dict) -> EvalSample:
    question = _pick(row, _QUESTION_KEYS)
    if question is None:
        raise ValueError(f"Row is missing a question field: {row!r}")
    metadata = row.get("metadata") or {}
    return EvalSample(
        question=str(question),
        answer=_pick(row, _ANSWER_KEYS),
        contexts=_as_contexts(_pick(row, _CONTEXT_KEYS)),
        ground_truth=_pick(row, _GROUND_TRUTH_KEYS),
        metadata=metadata if isinstance(metadata, dict) else {},
    )


class Dataset:
    """A list of :class:`EvalSample` with loaders/savers for common formats."""

    def __init__(self, samples: Iterable[EvalSample]):
        self.samples = list(samples)

    @classmethod
    def from_questions(cls, questions: Iterable[str | dict]) -> "Dataset":
        samples = []
        for item in questions:
            if isinstance(item, EvalSample):
                samples.append(item)
            elif isinstance(item, str):
                samples.append(EvalSample(question=item))
            elif isinstance(item, dict):
                samples.append(_sample_from_mapping(item))
            else:
                raise TypeError(f"Unsupported question item: {item!r}")
        return cls(samples)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Dataset":
        samples = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(_sample_from_mapping(json.loads(line)))
        return cls(samples)

    @classmethod
    def from_csv(cls, path: str | Path) -> "Dataset":
        with Path(path).open("r", encoding="utf-8", newline="") as f:
            return cls(_sample_from_mapping(row) for row in csv.DictReader(f))

    def to_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for sample in self.samples:
                row = {"question": sample.question}
                if sample.answer is not None:
                    row["answer"] = sample.answer
                if sample.contexts is not None:
                    row["contexts"] = sample.contexts
                if sample.ground_truth is not None:
                    row["ground_truth"] = sample.ground_truth
                if sample.metadata:
                    row["metadata"] = sample.metadata
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def __iter__(self):
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def save_questions(questions: list[str], path: str | Path | None = None) -> Path:
    """Backward-compatible helper used by the question generator."""
    target = Path(path) if path is not None else QUESTIONS_FILE
    return Dataset.from_questions(questions).to_jsonl(target)


def load_questions(path: str | Path | None = None) -> list[str]:
    """Backward-compatible helper returning just the question strings."""
    target = Path(path) if path is not None else QUESTIONS_FILE
    if not target.exists():
        raise FileNotFoundError(
            f"No questions found at {target}. "
            "Run `python -m rag_evaluation.generate_questions` first."
        )
    return [sample.question for sample in Dataset.from_jsonl(target)]
