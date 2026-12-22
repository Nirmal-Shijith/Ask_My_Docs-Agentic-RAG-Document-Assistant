import uuid
from app.chunking.chunker import chunk_text


def chunk_document(doc: dict):
    if not doc:
        return []

    chunks = chunk_text(doc["text"])
    for chunk in chunks:
        chunk["doc_id"] = doc["doc_id"]
        chunk["file_path"] = doc["file_path"]
        chunk["point_id"] = str(uuid.uuid4())
    return chunks
