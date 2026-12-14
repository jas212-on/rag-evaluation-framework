import argparse
from ingest import ingest
from rag_graph import run

def main():
    parser = argparse.ArgumentParser(description="RAG pipeline with LangGraph, Gemini, Pinecone")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents from ./docs into Pinecone")
    parser.add_argument("--docs", default="./docs", help="Path to documents folder")
    parser.add_argument("--query", type=str, help="Ask a question")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.docs)

    if args.query:
        answer = run(args.query)
        print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()