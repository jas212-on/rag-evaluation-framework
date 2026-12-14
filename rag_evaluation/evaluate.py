from __future__ import annotations

import argparse
import importlib
import sys
from datetime import datetime
from pathlib import Path

from .config import LOCAL_PIPELINE_DIR, QUESTIONS_FILE, RESULTS_DIR
from .dataset import Dataset
from .runner import evaluate

DEFAULT_PIPELINE = "rag_adapter:query"


def load_pipeline(spec: str, path: Path | None = None):
    """Load ``module:attribute``; defaults to the ``query`` attribute."""
    if path is not None:
        sys.path.insert(0, str(path))
    module_name, _, attribute = spec.partition(":")
    attribute = attribute or "query"
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise SystemExit(f"Could not import pipeline module '{module_name}': {error}")
    try:
        return getattr(module, attribute)
    except AttributeError:
        raise SystemExit(
            f"Pipeline module '{module_name}' has no attribute '{attribute}'."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate any RAG pipeline with Ragas-style metrics."
    )
    parser.add_argument(
        "--pipeline",
        help="Pipeline as 'module:function' (or 'module:object' with .query). "
        f"Defaults to the local adapter ({DEFAULT_PIPELINE}).",
    )
    parser.add_argument(
        "--pipeline-path",
        help="Directory prepended to sys.path before importing the pipeline.",
    )
    parser.add_argument(
        "--dataset", help=f"Questions JSONL file (default: {QUESTIONS_FILE})."
    )
    parser.add_argument("--query", help="Evaluate a single ad-hoc question.")
    parser.add_argument("--out", help="Output CSV path.")
    parser.add_argument("--limit", type=int, help="Limit number of questions.")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel samples.")
    parser.add_argument("--provider", help="LLM provider (google, openai).")
    parser.add_argument("--model", help="Evaluation LLM model name.")
    parser.add_argument("--embeddings-model", help="Embedding model name.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress.")
    args = parser.parse_args()

    if args.query:
        dataset = Dataset.from_questions([args.query])
    else:
        dataset_path = Path(args.dataset) if args.dataset else QUESTIONS_FILE
        dataset = Dataset.from_jsonl(dataset_path)
        if args.limit:
            dataset = Dataset(dataset.samples[: args.limit])

    if args.pipeline_path:
        pipeline_path = Path(args.pipeline_path)
    elif args.pipeline:
        pipeline_path = None
    else:
        pipeline_path = LOCAL_PIPELINE_DIR if LOCAL_PIPELINE_DIR.exists() else None

    rag = load_pipeline(args.pipeline or DEFAULT_PIPELINE, pipeline_path)

    report = evaluate(
        rag=rag,
        dataset=dataset,
        provider=args.provider,
        model=args.model,
        embeddings_model=args.embeddings_model,
        max_concurrency=args.concurrency,
        progress=not args.quiet,
    )

    out = (
        Path(args.out)
        if args.out
        else RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    report.to_csv(out)
    print()
    report.print_summary()
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
