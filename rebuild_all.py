import sys
from app.ingest.loaders import ingest_file
from app.chunking.document_chunker import chunk_document
from app.vectorstore.indexer import index_chunks
from app.retrieval.bm25_index import create_or_rebuild_index

DEFAULT_DOC_PATH = "data/raw_docs/sample2.pdf"


def main():
    file_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DOC_PATH
    doc = ingest_file(file_path)
    if not doc:
        raise ValueError(f"Unsupported or unreadable file: {file_path}")

    chunks = chunk_document(doc)
    create_or_rebuild_index(chunks)
    index_chunks(chunks)
    print("Both BM25 and Vector indexes rebuilt successfully.")


if __name__ == "__main__":
    main()
