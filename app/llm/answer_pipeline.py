import json
from app.llm.client import generate_answer
from app.llm.prompt import build_context, build_prompt


def answer_question(query: str, top_chunks: list[dict]) -> dict:
    context = build_context(top_chunks)
    prompt = build_prompt(query, context)
    raw_output = generate_answer(prompt)

    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError:
        cleaned = raw_output.strip()
        if cleaned:
            return {
                "answer": cleaned,
                "citations": [],
                "confidence": 0.6,
            }
        return {
            "answer": "Insufficient information",
            "citations": [],
            "confidence": 0.0,
        }

    answer = result.get("answer", "").strip() or "Insufficient information"
    citations = result.get("citations", [])
    if not isinstance(citations, list):
        citations = []

    confidence = result.get("confidence", 0.6)
    if not isinstance(confidence, (int, float)):
        confidence = 0.6
    confidence = max(0.0, min(float(confidence), 1.0))

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
    }
