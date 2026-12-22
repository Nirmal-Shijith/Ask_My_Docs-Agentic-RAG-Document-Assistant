import tiktoken
from app.chunking.preprocess import preprocess_text

ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = ENCODER.encode(preprocess_text(text))
    step = chunk_size - overlap
    chunks = []

    for chunk_id, start in enumerate(range(0, len(tokens), step)):
        chunk_tokens = tokens[start:start + chunk_size]
        chunks.append({
            "chunk_id": chunk_id,
            "text": ENCODER.decode(chunk_tokens),
            "token_count": len(chunk_tokens),
        })

    return chunks
