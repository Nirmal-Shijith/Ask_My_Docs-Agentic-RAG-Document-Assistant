from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from app.config import QDRANT_COLLECTION, QDRANT_URL

VECTOR_SIZE = 1024


class QdrantStore:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, check_compatibility=False)

    def create_collection(self):
        collections = self.client.get_collections().collections
        if QDRANT_COLLECTION not in {c.name for c in collections}:
            self.client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        points = [
            PointStruct(
                id=chunk["point_id"],
                vector=vector,
                payload={
                    "doc_id": chunk["doc_id"],
                    "file_path": chunk["file_path"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                },
            )
            for chunk, vector in zip(chunks, embeddings)
        ]

        self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)
