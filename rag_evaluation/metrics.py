from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod

from .prompts import (
    CONTEXT_EXTRACTION_PROMPT,
    QUESTION_GENERATION_PROMPT,
    STATEMENT_EXTRACTION_PROMPT,
    STATEMENT_VERIFICATION_PROMPT,
)
from .providers import call_with_retry
from .schemas import QuestionList, SentenceList, StatementList, VerdictList
from .types import EvalContext


class BaseMetric(ABC):
    """Stateless metric: dependencies arrive through ``EvalContext``."""

    name: str

    @abstractmethod
    def score(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ctx: EvalContext,
    ) -> float:
        ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class Faithfulness(BaseMetric):
    name = "faithfulness"

    def score(self, question, answer, contexts, ctx) -> float:
        context = "\n\n".join(contexts).strip()
        if not answer.strip() or not context:
            return 0.0

        statement_llm = ctx.llm.with_structured_output(StatementList)
        statement_result = call_with_retry(
            lambda: (STATEMENT_EXTRACTION_PROMPT | statement_llm).invoke(
                {"question": question, "answer": answer}
            )
        )
        statements = [s.strip() for s in statement_result.statements if s.strip()]
        if not statements:
            return 0.0

        formatted = "\n".join(f"statement: {s}" for s in statements)
        verdict_llm = ctx.llm.with_structured_output(VerdictList)
        verdict_result = call_with_retry(
            lambda: (STATEMENT_VERIFICATION_PROMPT | verdict_llm).invoke(
                {"context": context, "statements": formatted}
            )
        )
        supported = sum(1 for v in verdict_result.verdicts if v.verdict)
        supported = min(supported, len(statements))
        return supported / len(statements)


class AnswerRelevance(BaseMetric):
    name = "answer_relevance"

    def score(self, question, answer, contexts, ctx) -> float:
        if not answer.strip():
            return 0.0

        question_llm = ctx.llm.with_structured_output(QuestionList)
        question_result = call_with_retry(
            lambda: (QUESTION_GENERATION_PROMPT | question_llm).invoke(
                {"answer": answer, "n": ctx.n_questions}
            )
        )
        generated = [q.strip() for q in question_result.questions if q.strip()]
        generated = generated[: ctx.n_questions]
        if not generated:
            return 0.0

        vectors = call_with_retry(
            lambda: ctx.embeddings.embed_documents([question] + generated),
            delay=False,
        )
        original, candidates = vectors[0], vectors[1:]
        similarity = sum(_cosine(original, v) for v in candidates) / len(candidates)
        return max(0.0, min(1.0, similarity))


class ContextRelevance(BaseMetric):
    name = "context_relevance"

    def score(self, question, answer, contexts, ctx) -> float:
        context = "\n\n".join(contexts).strip()
        if not context:
            return 0.0

        sentences = _split_sentences(context)
        if not sentences:
            return 0.0

        sentence_llm = ctx.llm.with_structured_output(SentenceList)
        extraction = call_with_retry(
            lambda: (CONTEXT_EXTRACTION_PROMPT | sentence_llm).invoke(
                {"question": question, "context": context}
            )
        )
        extracted = [s.strip() for s in extraction.sentences if s.strip()]
        if not extracted:
            return 0.0
        if any("insufficient information" in s.lower() for s in extracted):
            return 0.0

        return min(len(extracted) / len(sentences), 1.0)


def default_metrics() -> list[BaseMetric]:
    return [Faithfulness(), AnswerRelevance(), ContextRelevance()]
