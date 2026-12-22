import os
import shutil
from whoosh.fields import ID, Schema, TEXT
from whoosh.index import create_in, open_dir
from whoosh.qparser import QueryParser

INDEX_DIR = "bm25_index"

schema = Schema(
    point_id=ID(stored=True),
    content=TEXT(stored=True),
)


def create_or_rebuild_index(chunks: list[dict]):
    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)
    os.mkdir(INDEX_DIR)

    ix = create_in(INDEX_DIR, schema)
    writer = ix.writer()
    for chunk in chunks:
        writer.add_document(
            point_id=chunk["point_id"],
            content=chunk["text"],
        )
    writer.commit()


def bm25_search(query: str, top_k: int = 50) -> list[str]:
    if not os.path.exists(INDEX_DIR):
        return []

    ix = open_dir(INDEX_DIR)
    with ix.searcher() as searcher:
        qp = QueryParser("content", schema=ix.schema)
        hits = searcher.search(qp.parse(query), limit=top_k)
        return [hit["point_id"] for hit in hits]
