from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

from .adapters import as_rag
from .dataset import Dataset
from .metrics import BaseMetric, default_metrics
from .providers import build_context
from .reporting import EvalReport
from .types import EvalContext, EvalResult, EvalSample, RAGResponse


def _response_for(sample: EvalSample, rag) -> RAGResponse:
    if sample.answer is not None:
        return RAGResponse(
            answer=sample.answer,
            contexts=sample.contexts or [],
            metadata=sample.metadata,
        )
    return rag.query(sample.question)


def _evaluate_sample(
    sample: EvalSample,
    rag,
    metrics: list[BaseMetric],
    ctx: EvalContext,
) -> EvalResult:
    try:
        response = _response_for(sample, rag)
    except Exception as error:  # noqa: BLE001 - recorded, not swallowed silently
        return EvalResult(
            question=sample.question,
            answer="",
            contexts=[],
            scores={metric.name: None for metric in metrics},
            errors={"pipeline": str(error)},
            metadata=sample.metadata,
        )

    result = EvalResult(
        question=sample.question,
        answer=response.answer,
        contexts=response.contexts,
        metadata={**sample.metadata, **response.metadata},
    )
    for metric in metrics:
        try:
            result.scores[metric.name] = float(
                metric.score(sample.question, response.answer, response.contexts, ctx)
            )
        except Exception as error:  # noqa: BLE001 - isolate per-metric failures
            result.scores[metric.name] = None
            result.errors[metric.name] = str(error)
    return result


def _format_scores(result: EvalResult) -> str:
    parts = []
    for name, score in result.scores.items():
        parts.append(f"{name}={'n/a' if score is None else f'{score:.3f}'}")
    return "  ".join(parts)


def evaluate(
    rag,
    dataset: Dataset | Iterable[str | dict],
    metrics: list[BaseMetric] | None = None,
    llm=None,
    embeddings=None,
    n_questions: int | None = None,
    max_concurrency: int = 1,
    progress: bool = False,
    provider: str | None = None,
    model: str | None = None,
    embeddings_model: str | None = None,
) -> EvalReport:
    """Evaluate any RAG pipeline with Ragas metrics.

    ``rag`` may be a callable ``fn(question) -> dict`` or any object exposing
    ``query(question)``. A pipeline call is only made when a sample has no
    pre-filled ``answer``; this allows evaluating saved outputs offline.
    """
    rag_system = as_rag(rag)
    if not isinstance(dataset, Dataset):
        dataset = Dataset.from_questions(dataset)

    ctx = build_context(
        llm=llm,
        embeddings=embeddings,
        n_questions=n_questions,
        provider=provider,
        model=model,
        embeddings_model=embeddings_model,
    )
    metric_list = list(metrics) if metrics is not None else default_metrics()

    if max_concurrency and max_concurrency > 1 and len(dataset) > 1:
        with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            results = list(
                executor.map(
                    lambda sample: _evaluate_sample(
                        sample, rag_system, metric_list, ctx
                    ),
                    dataset.samples,
                )
            )
    else:
        results = []
        for index, sample in enumerate(dataset.samples, 1):
            if progress:
                print(f"[{index}/{len(dataset)}] {sample.question}")
            result = _evaluate_sample(sample, rag_system, metric_list, ctx)
            results.append(result)
            if progress:
                print(f"  {_format_scores(result)}")

    return EvalReport(results=results, metrics=[metric.name for metric in metric_list])
