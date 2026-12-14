from __future__ import annotations

import argparse
import math
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import DEFAULT_DOCS, QUESTIONS_FILE
from .dataset import save_questions
from .prompts import DATASET_QUESTION_PROMPT
from .providers import call_with_retry, get_llm
from .schemas import QuestionList


def load_documents(docs_path: Path):
    doc_path = str(docs_path)
    loader = DirectoryLoader(
        doc_path, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=False
    )
    documents = loader.load()
    try:
        txt_loader = DirectoryLoader(
            doc_path, glob="**/*.txt", loader_cls=TextLoader, show_progress=False
        )
        documents.extend(txt_loader.load())
    except Exception:
        pass
    return documents


def generate(docs_path: Path, n: int, llm) -> list[str]:
    question_llm = llm.with_structured_output(QuestionList)
    documents = load_documents(docs_path)
    if not documents:
        raise ValueError(f"No documents found under {docs_path}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    if not chunks:
        raise ValueError("Documents contained no usable text")

    per_chunk = max(1, math.ceil(n / len(chunks)))
    questions: list[str] = []
    seen: set[str] = set()

    for chunk in chunks:
        remaining = n - len(questions)
        if remaining <= 0:
            break
        payload = chunk.page_content[:6000]
        result = call_with_retry(
            lambda payload=payload, count=min(per_chunk, remaining): (
                DATASET_QUESTION_PROMPT | question_llm
            ).invoke({"context": payload, "n": count})
        )
        for question in result.questions:
            question = question.strip()
            key = question.lower()
            if question and key not in seen:
                seen.add(key)
                questions.append(question)
                if len(questions) >= n:
                    break

    return questions[:n]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate evaluation questions from documents using an LLM."
    )
    parser.add_argument(
        "--docs", default=str(DEFAULT_DOCS), help="Documents folder."
    )
    parser.add_argument("--n", type=int, default=10, help="Number of questions.")
    parser.add_argument(
        "--out", default=str(QUESTIONS_FILE), help="Output questions JSONL path."
    )
    parser.add_argument("--provider", help="LLM provider (google, openai).")
    parser.add_argument("--model", help="LLM model name.")
    args = parser.parse_args()

    llm = get_llm(provider=args.provider, model=args.model)
    questions = generate(Path(args.docs), args.n, llm)
    if not questions:
        print("No questions were generated.")
        return

    path = save_questions(questions, args.out)
    print(f"Generated {len(questions)} questions -> {path}")
    for question in questions:
        print(f"  - {question}")


if __name__ == "__main__":
    main()
