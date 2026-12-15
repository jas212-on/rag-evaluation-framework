import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-index")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
# Embedding provider: "local" (sentence-transformers, no quota), "pinecone"
# (Pinecone Inference), or "gemini" (Google API). Ingestion and retrieval share
# this choice so stored and query vectors live in the same space.
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
PINECONE_EMBEDDING_MODEL = os.getenv("PINECONE_EMBEDDING_MODEL", "multilingual-e5-large")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Index dimension must match the embedding model's output size.
_DEFAULT_EMBEDDING_DIMS = {
    "local": 768,      # BAAI/bge-base-en-v1.5
    "pinecone": 1024,  # multilingual-e5-large
    "gemini": 3072,    # gemini-embedding-001
}
EMBEDDING_DIM = int(
    os.getenv(
        "EMBEDDING_DIM",
        str(_DEFAULT_EMBEDDING_DIMS.get(EMBEDDING_PROVIDER, 3072)),
    )
)

# Two-stage retrieval: wide recall from Pinecone, then cross-encoder rerank.
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "12"))
RERANK_K = int(os.getenv("RERANK_K", "4"))
RERANK_DENSE_KEEP = int(os.getenv("RERANK_DENSE_KEEP", "2"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Sentence-level compression after reranking.
COMPRESS_MODE = os.getenv("COMPRESS_MODE", "rerank")
COMPRESS_SENTENCES = os.getenv("COMPRESS_SENTENCES", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
COMPRESS_TOP_N = int(os.getenv("COMPRESS_TOP_N", "8"))
COMPRESS_MIN_SCORE = float(os.getenv("COMPRESS_MIN_SCORE", "-100"))
COMPRESS_NEIGHBORS = int(os.getenv("COMPRESS_NEIGHBORS", "1"))

# PDF text cleanup during ingestion.
CLEAN_DOCS = os.getenv("CLEAN_DOCS", "true").lower() in ("1", "true", "yes", "on")

# Ingestion pacing to stay inside the free-tier embedding quota.
INGEST_BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "8"))
INGEST_DELAY = float(os.getenv("INGEST_DELAY", "6"))