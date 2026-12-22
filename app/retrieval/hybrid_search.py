from qdrant_client import QdrantClient
from app.config import QDRANT_COLLECTION, QDRANT_URL
from app.retrieval.bm25_index import bm25_search
from app.retrieval.vector_search import VectorSearcher


class HybridSearcher:
    def __init__(self):
        self.vector_searcher = VectorSearcher()
        self.client = QdrantClient(url=QDRANT_URL, check_compatibility=False)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        dense_results = self.vector_searcher.search(query, top_k=top_k * 2)
        bm25_point_ids = bm25_search(query, top_k=top_k * 2)

        merged_point_ids = list(
            dict.fromkeys(
                [r["point_id"] for r in dense_results] + bm25_point_ids
            )
        )
        if not merged_point_ids:
            return []

        points = self.client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=merged_point_ids,
        )

        results = [
            {
                "point_id": p.id,
                "doc_id": (p.payload or {}).get("doc_id"),
                "file_path": (p.payload or {}).get("file_path"),
                "chunk_text": (p.payload or {}).get("text"),
            }
            for p in points
        ]
        return results[:top_k]
