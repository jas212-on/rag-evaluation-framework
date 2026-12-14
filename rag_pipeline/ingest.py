import os
import time
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_CLOUD,
    PINECONE_REGION, EMBEDDING_MODEL, EMBEDDING_DIM,
    CHUNK_SIZE, CHUNK_OVERLAP
)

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
        embedding=GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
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

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    vectorstore = init_pinecone()
    vectorstore.add_documents(chunks)
    print(f"Ingested {len(chunks)} chunks into Pinecone index '{PINECONE_INDEX_NAME}'")
    return vectorstore

if __name__ == "__main__":
    ingest()