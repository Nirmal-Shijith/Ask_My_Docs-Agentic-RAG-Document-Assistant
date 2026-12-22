from app.embeddings.embedder import Embedder
from app.vectorstore.qdrant_store import QdrantStore

def index_chunks(chunks: list[dict]):
    embedder = Embedder()
    store = QdrantStore()

    store.create_collection()

    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)

    store.upsert_chunks(chunks, embeddings)
