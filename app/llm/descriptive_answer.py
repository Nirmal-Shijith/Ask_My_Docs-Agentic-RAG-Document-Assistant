from app.llm.client import generate_answer


def clean_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


def descriptive_answer(top_chunks: list[dict]) -> dict:
    if not top_chunks:
        return {
            "answer": "Insufficient information",
            "citations": [],
            "confidence": 0.0,
        }

    seen = set()
    cleaned_parts = []
    for chunk in top_chunks:
        text = clean_text(chunk["chunk_text"])
        short_key = text[:150]
        if short_key not in seen:
            seen.add(short_key)
            cleaned_parts.append(text)

    context = " ".join(cleaned_parts[:3])[:1200]
    prompt = f"""
You are a document summarization assistant.

Using ONLY the context below,
write a short, clean, professional answer
for a normal user.

Do NOT repeat text.
Do NOT copy raw chunks.
Do NOT hallucinate.
Do NOT use outside knowledge.

Start with:
"Based on the document, ..."

Keep the answer concise and natural.

Context:
{context}
"""

    try:
        final_answer = generate_answer(prompt)
        if not final_answer:
            raise ValueError("Empty LLM response")
    except Exception:
        final_answer = f"Based on the document, {context[:600]}"

    return {
        "answer": final_answer,
        "citations": list(range(1, min(4, len(cleaned_parts) + 1))),
        "confidence": 0.8,
    }
