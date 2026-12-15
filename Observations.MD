# Observations

**Evaluation document:** `rag_pipeline/docs/ISOC-History-of-the-Internet_1997.pdf`

## Observation 1 — Initial metric scores

**Question evaluated:** "What is the internet"

| Metric | Score |
| --- | --- |
| Faithfulness | 1.000 (high) |
| Answer Relevance | 0.877 (high) |
| Context Relevance | 0.083 (low) |

**Notes:**
- Faithfulness and Answer Relevance scored high: the answer is grounded in the retrieved context and addresses the question.
- Context Relevance scored low: `extracted relevant sentences / total sentences in retrieved context`. With `TOP_K=5` chunks retrieved, the denominator is large, so most retrieved sentences are not needed to answer the question and the ratio stays small.
- The low context relevance is inherent to the paper's formula (it penalizes redundant context), not necessarily a retrieval failure.

## Observation 2 — Improving Context Relevance (16-question set)

**Setup:** same ISOC document; 16 questions generated from the document and manually reviewed.
Changes were applied in stages against a fixed question set, so each row differs from the previous
by roughly one change.

### Steps taken

1. **Reduce chunk size (1000/200 -> 500/50 chunks).** Tighter chunks put less unrelated text in
   each piece, but Context Relevance barely moved: retrieval still returned several full chunks,
   most of whose sentences were not needed. On its own this did not produce a meaningful gain.
2. **Rerank the retrieved documents.** Retrieve a wider set (12 candidates), score each chunk with
   a local cross-encoder, and keep the top 4. Context Relevance rose only a little (0.046 -> 0.085):
   reranking reorders chunks but does not remove the unused sentences still inside each chunk.
3. **Compress the context.**
   - **Local compression** (`COMPRESS_MODE=rerank`): the cross-encoder scores individual sentences
     and keeps only the top relevant ones (+ neighbours). Context Relevance 0.116.
   - **LLM compression** (`COMPRESS_MODE=llm`): Gemini extracts only the sentences needed to answer.
     Context Relevance 0.906 — the significant jump, because the context handed to the generator
     (and scored by the evaluator) is now just 1-3 sentences instead of several full chunks.

### Ingestion side-effect: embedding quota -> local embedder

Reducing the chunk size multiplied the number of chunks (this PDF produced ~135). Each chunk is a
separate `gemini-embedding-001` request, so during re-ingestion the free Gemini tier hit its rate
limit (HTTP 429 `RESOURCE_EXHAUSTED`) partway through (~40/135 chunks), and the retries could not
finish. We switched the embedding provider to a local Hugging Face model
(`BAAI/bge-base-en-v1.5`, 768 dimensions, `EMBEDDING_PROVIDER=local`) and re-ingested all 135
chunks. Ingestion is now offline and quota-free; answer generation at query time still uses Gemini.

### Results (16 questions)

| Run | Retrieval / compression | Faithfulness | Answer Relevance | Context Relevance |
| --- | --- | --- | --- | --- |
| Baseline | k=5, 1000/200 chunks, no rerank/compression | 0.967 | 0.937 | 0.046 |
| Rerank | 500/50 chunks; retrieve 12 -> cross-encoder top 4 | 0.938 | 0.939 | 0.085 |
| Rerank + local compression | same retrieval; local cross-encoder sentence compression | 0.979 | 0.944 | 0.116 |
| Rerank + LLM compression | same retrieval; Gemini extracts only needed sentences | 0.938 | 0.927 | 0.906 |

Reports: `baseline_16q.csv`, `improved_16q.csv`, `improved2_16q.csv`, `llm_compress_16q.csv` in
`rag_evaluation/results/`.

**Notes:**
- Context Relevance rose from 0.046 (baseline) to 0.085 (rerank), then 0.116 with local compression,
  and ~20x (0.906) with LLM compression.
- LLM compression returns 1-3 sentences per question, so contexts are small and focused; spot
  checks showed the multi-part answers (e.g., the four aspects of Internet history) are complete.
- Cross-encoder reranking alone can demote a topically correct chunk (e.g., the chunk listing the
  four aspects), so the top dense hits are kept as a recall safety net (`RERANK_DENSE_KEEP`).
- The faithfulness dip is metric variance: one sample (telegraph/telephone/radio/computer) scored
  0.0 even though the answer is directly supported by the only retrieved sentence. Similar one-off
  0.0/0.5 values appeared in earlier runs.
- PDF cleanup (headers, footers, page numbers) plus 500/50 chunks reduced boilerplate in the
  candidate pool before compression.
