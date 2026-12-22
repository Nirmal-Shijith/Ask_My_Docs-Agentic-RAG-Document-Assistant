from qdrant_client import QdrantClient
from app.config import QDRANT_COLLECTION, QDRANT_URL
from app.embeddings.embedder import Embedder


class VectorSearcher:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
        self.embedder = Embedder()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vector = self.embedder.embed_query(query)
        response = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            limit=top_k,
        )

        return [
            {
                "point_id": point.id,
                "score": point.score,
                "doc_id": (point.payload or {}).get("doc_id"),
                "file_path": (point.payload or {}).get("file_path"),
                "chunk_text": (point.payload or {}).get("text"),
            }
            for point in response.points
        ]
