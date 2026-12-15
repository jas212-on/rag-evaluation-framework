# RAG Pipeline + Ragas Evaluation

This project implements a Retrieval-Augmented Generation (RAG) pipeline and evaluates it with the
three reference-free metrics introduced in the **Ragas** paper.

> **Paper:** Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023).
> *Ragas: Automated Evaluation of Retrieval Augmented Generation.*
> arXiv:[2309.15217](https://arxiv.org/abs/2309.15217) — see [`ragas_paper.pdf`](./ragas_paper.pdf).

Ragas is an **evaluation framework**, not a RAG builder. It scores a RAG system on three quality
dimensions **without needing human-annotated reference answers**:

| Metric | What it measures | Formula (paper §3) |
| --- | --- | --- |
| **Faithfulness** | Is the answer grounded in the retrieved context? | `supported statements / total statements` |
| **Answer Relevance** | Does the answer actually address the question? | `mean(cosine(embed(q), embed(q_i)))` over `n` questions generated from the answer |
| **Context Relevance** | Is the retrieved context focused (little irrelevant text)? | `extracted relevant sentences / total sentences in context` |

## Use it with any RAG pipeline

`rag_evaluation/` has no hard dependency on this repo. Copy the folder into your project and expose
your pipeline as a callable returning an answer plus the retrieved contexts:

```python
# my_pipeline.py
def my_rag(question: str) -> dict:
    return {"answer": answer, "contexts": [chunk.page_content for chunk in retrieved]}
```

### Library API

```python
from rag_evaluation import evaluate, Dataset
from rag_evaluation.metrics import Faithfulness, AnswerRelevance, ContextRelevance

report = evaluate(
    rag=my_rag,                                      # callable, or object with .query()
    dataset=Dataset.from_questions(["...", "..."]),  # or from_jsonl / from_csv
    metrics=[Faithfulness(), AnswerRelevance(), ContextRelevance()],
    # llm=..., embeddings=...                        # optional; defaults from env
)
report.to_csv("results.csv")
report.to_markdown("results.md")
print(report.summary())
```

`llm`/`embeddings` can be any LangChain chat/embedding model; the default provider is Google
(Gemini), configured with `EVAL_PROVIDER`, `EVAL_MODEL`, `EMBEDDING_MODEL`. Framework helpers live in
`rag_evaluation.adapters` (`CallableRAG`, `LangChainRAG`, `RetrieverChainRAG`, `LangGraphRAG`).
A sample can carry pre-filled `answer`/`contexts` to evaluate saved outputs offline without calling
the pipeline.

### CLI (works for any project)

```bash
python -m rag_evaluation.evaluate \
    --pipeline "my_pipeline:my_rag" --pipeline-path ./src \
    --dataset questions.jsonl --out results.csv
```

`--pipeline` takes `module:function` (or `module:object` with a `.query` method).

Datasets are JSONL: one `{"question": "..."}` per line. Samples may optionally include `answer`,
`contexts` (a list), and `ground_truth`; when `answer` is present the pipeline is not called, which
lets you score saved outputs offline.

## Workflow

### 1. Ingestion

```
docs/*.pdf
   -> load (PyPDFLoader / TextLoader)
   -> clean (drop repeated headers/footers, page numbers; CLEAN_DOCS)
   -> split into chunks (RecursiveCharacterTextSplitter, CHUNK_SIZE / CHUNK_OVERLAP)
   -> embed (EMBEDDING_PROVIDER; local bge-base-en-v1.5 by default)
   -> upsert into Pinecone (cosine, serverless)
```

`rag_pipeline/ingest.py` recreates the Pinecone index on every run (its dimension follows
`EMBEDDING_DIM`, which defaults per provider), waits until it is ready, then uploads the chunks in
batches (`INGEST_BATCH_SIZE` / `INGEST_DELAY`). Embeddings default to a local Hugging Face model
(`EMBEDDING_PROVIDER=local`), so ingestion needs no external quota; set `EMBEDDING_PROVIDER=gemini`
or `pinecone` to use a hosted embedder instead (re-ingest after switching, since the dimension
changes). The current evaluation document is
`rag_pipeline/docs/ISOC-History-of-the-Internet_1997.pdf`.

### 2. Query / Generation

```
question
   -> embed question (same embedding model)
   -> retrieve RETRIEVE_K candidates from Pinecone (wide recall)
   -> cross-encoder rerank -> RERANK_K chunks
      (+ RERANK_DENSE_KEEP dense leaders kept as a recall safety net)
   -> context compression (COMPRESS_MODE):
        rerank = local cross-encoder keeps top COMPRESS_TOP_N sentences
        llm    = Gemini extracts only the sentences needed to answer
   -> prompt Gemini with compressed context + question
   -> answer (in the language of the question)
```

Implemented as a LangGraph state graph in `rag_pipeline/rag_graph.py`
(`retrieve -> rerank -> compress -> generate`). `run_with_context()` returns the full triple used
for evaluation; `contexts` are exactly the compressed sentences that were sent to the generator:

```python
{
    "question": str,
    "answer": str,
    "contexts": [str, ...],   # retrieved chunk text
    "sources": [dict, ...],   # chunk metadata
}
```

### 3. Evaluation (Ragas metrics)

```
for each question q:
    q, context c, answer a  =  run_with_context(q)

    Faithfulness(a, c):
        statements = LLM splits a into atomic statements S
        verdicts   = LLM checks each statement against c
        score      = supported / |S|

    Answer Relevance(q, a):
        q_i        = LLM generates n questions from a
        score      = mean(cosine(embed(q), embed(q_i)))

    Context Relevance(q, c):
        extracted  = LLM selects only sentences of c needed to answer q
        score      = |extracted| / |sentences in c|

    record row -> results/eval_<timestamp>.csv
```

All LLM parsing uses structured output (Pydantic models in `rag_evaluation/schemas.py`). Calls are
sequential with a delay and 429 backoff to stay within free-tier rate limits.

## Project structure

```
.
├── ragas_paper.pdf                 # Reference paper
├── .env.example                    # Shared env template (copy to .env)
├── requirements.txt                # Shared deps for both packages
├── rag_evaluation/                 # Reusable evaluation library (drop-in)
│   ├── __init__.py                 # Public API exports
│   ├── types.py                    # RAGResponse, EvalSample, EvalResult, EvalContext
│   ├── adapters.py                 # Callable/LangChain/RetrieverChain/LangGraph adapters
│   ├── providers.py                # get_llm/get_embeddings, retry/backoff
│   ├── metrics.py                  # Faithfulness, AnswerRelevance, ContextRelevance
│   ├── prompts.py                  # prompts from the paper
│   ├── schemas.py                  # structured-output schemas
│   ├── dataset.py                  # Dataset (JSONL/CSV) + legacy helpers
│   ├── runner.py                   # evaluate() orchestration
│   ├── reporting.py                # EvalReport -> CSV/JSON/Markdown
│   ├── config.py                   # env defaults used by the CLI
│   ├── generate_questions.py       # auto-generate a question set from docs
│   ├── evaluate.py                 # evaluation CLI
│   ├── data/questions.jsonl        # generated evaluation questions
│   └── results/                    # eval_<timestamp>.csv score reports
├── rag_pipeline/
│   ├── config.py                   # env-driven configuration
│   ├── prompts.py                  # RAG generation + compression prompts
│   ├── clean.py                    # PDF text cleanup (headers, page numbers)
│   ├── ingest.py                   # clean + chunk + embed + upsert to Pinecone
│   ├── retrieval.py                # retrieve -> cross-encoder rerank -> compress
│   ├── rag_graph.py                # LangGraph retrieve -> rerank -> compress -> generate
│   ├── rag_adapter.py              # exposes query(question) for the evaluator
│   ├── main.py                     # CLI (--ingest / --query)
│   └── docs/                       # source documents
└── Observations.MD                 # notes on metric results
```

## Setup

```bash
pip install -r requirements.txt
```

Create a shared `.env` in the project root (copy the template), then fill in your keys:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=ragas
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
EMBEDDING_PROVIDER=local          # local | pinecone | gemini
LOCAL_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
# EMBEDDING_DIM=768               # defaults: local=768, pinecone=1024, gemini=3072
GEMINI_MODEL=gemini-2.5-flash
CHUNK_SIZE=500
CHUNK_OVERLAP=50
CLEAN_DOCS=true

RETRIEVE_K=12
RERANK_K=4
RERANK_DENSE_KEEP=2
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

COMPRESS_SENTENCES=true
COMPRESS_MODE=llm          # or "rerank" for a local-only compressor
COMPRESS_TOP_N=8
COMPRESS_MIN_SCORE=-100
COMPRESS_NEIGHBORS=1

INGEST_BATCH_SIZE=8
INGEST_DELAY=6
```

Optional evaluation settings (defaults shown): `EVAL_PROVIDER=google`, `EVAL_MODEL=gemini-2.5-flash`,
`EMBEDDING_MODEL=gemini-embedding-001`, `N_QUESTIONS=3`, `EVAL_REQUEST_DELAY=5`, `EVAL_MAX_RETRIES=5`.

## Usage

Run pipeline commands from `rag_pipeline/`:

```bash
python main.py --ingest                      # build the Pinecone index from docs/
python main.py --query "What is the internet"
```

Generate an evaluation question set and run evaluation from the project root:

```bash
python -m rag_evaluation.generate_questions --n 10
python -m rag_evaluation.evaluate                 # evaluate the saved question set
python -m rag_evaluation.evaluate --query "..."   # evaluate a single ad-hoc query
```

Point the evaluator at any other pipeline with `--pipeline` / `--pipeline-path` (see above). When no
argument is given, `evaluate` uses `rag_evaluation/data/questions.jsonl` and the local pipeline
adapter (`rag_adapter:query`).

Results are written to `rag_evaluation/results/eval_<timestamp>.csv` with per-question scores and an
average summary.

## Notes

- **Reference-free:** no golden answers are required; the pipeline supplies the context and answer.
- **Language:** answers mirror the language of the question, even when the retrieved context is in
  another language (enforced in `rag_pipeline/prompts.py`).
- **Context Relevance depends heavily on context size.** The paper's formula divides by *all*
  context sentences, so wide retrieval penalizes the score. This pipeline addresses it with
  cross-encoder reranking plus context compression (`COMPRESS_MODE`). Measured on 16 questions:
  baseline 0.046, cross-encoder compression 0.116, LLM compression 0.906 (see
  [`Observations.MD`](./Observations.MD)).
- **`COMPRESS_MODE=llm`** adds one Gemini call per query but returns only the sentences needed to
  answer the question, which is exactly what the generator sees and the evaluator scores. Use
  `COMPRESS_MODE=rerank` for a local-only alternative with no extra API calls.
- **Rate limits:** the free Gemini tier allows 15 requests/minute. The evaluator runs sequentially
  with a delay and exponential backoff on 429 responses.
