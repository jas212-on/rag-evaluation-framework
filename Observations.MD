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
