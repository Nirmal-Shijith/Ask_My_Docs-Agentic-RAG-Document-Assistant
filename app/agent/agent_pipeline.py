from app.llm.answer_pipeline import answer_question
from app.reranker.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid_search import HybridSearcher

INVALID_ANSWERS = {
    "",
    "insufficient information",
    "not enough information",
    "unknown",
    "not found",
}


def agentic_answer(query: str) -> dict:
    hybrid = HybridSearcher()
    reranker = CrossEncoderReranker()

    query_attempts = [
        query,
        f"Who is {query}",
        f"Explain {query}",
        f"Describe {query}",
        f"Information about {query}",
    ]

    for attempt_query in query_attempts:
        candidates = hybrid.search(attempt_query, top_k=15)
        if not candidates:
            continue

        top_chunks = reranker.rerank(attempt_query, candidates, top_k=5)
        if not top_chunks:
            continue

        result = answer_question(attempt_query, top_chunks)
        answer = result.get("answer", "").strip().lower()

        if answer not in INVALID_ANSWERS:
            result["used_query"] = attempt_query
            result["source_chunks"] = [
                chunk.get("chunk_text", "") for chunk in top_chunks
            ]
            return result

    return {
        "answer": "Insufficient information",
        "citations": [],
        "confidence": 0.0,
        "used_query": None,
        "source_chunks": [],
    }
