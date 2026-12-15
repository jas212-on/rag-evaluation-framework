import os
import time
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_CLOUD,
    PINECONE_REGION, EMBEDDING_DIM, EMBEDDING_PROVIDER,
    CHUNK_SIZE, CHUNK_OVERLAP, CLEAN_DOCS,
    INGEST_BATCH_SIZE, INGEST_DELAY
)
from clean import clean_documents
from embeddings import get_embeddings

def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = pc.list_indexes().names()
    if PINECONE_INDEX_NAME in existing:
        pc.delete_index(PINECONE_INDEX_NAME)
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=EMBEDDING_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION)
    )
    while not pc.describe_index(PINECONE_INDEX_NAME).status.ready:
        time.sleep(1)
    return PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=get_embeddings()
    )

def ingest(docs_path="./docs"):
    loader = DirectoryLoader(docs_path, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
    docs = loader.load()
    # also load text files if present
    try:
        txt_loader = DirectoryLoader(docs_path, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
        docs.extend(txt_loader.load())
    except Exception:
        pass

    if CLEAN_DOCS:
        docs = clean_documents(docs)
    if not docs:
        raise ValueError(f"No usable text found under {docs_path}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    vectorstore = init_pinecone()
    _add_in_batches(vectorstore, chunks)
    print(f"Ingested {len(chunks)} chunks into Pinecone index '{PINECONE_INDEX_NAME}'")
    return vectorstore


def _is_rate_limit(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def _add_in_batches(vectorstore, chunks, batch_size=INGEST_BATCH_SIZE,
                    delay=INGEST_DELAY, max_retries=6):
    # Local embeddings have no external quota, so pacing only wastes time.
    if EMBEDDING_PROVIDER == "local":
        delay = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        for attempt in range(max_retries):
            try:
                vectorstore.add_documents(batch)
                break
            except Exception as error:
                if not _is_rate_limit(error) or attempt == max_retries - 1:
                    raise
                wait = max(delay, 20) * (attempt + 1)
                print(f"  embedding rate limit, retrying in {wait:.0f}s...")
                time.sleep(wait)
        print(f"  embedded {min(start + batch_size, len(chunks))}/{len(chunks)} chunks")
        if start + batch_size < len(chunks):
            time.sleep(delay)

if __name__ == "__main__":
    ingest()