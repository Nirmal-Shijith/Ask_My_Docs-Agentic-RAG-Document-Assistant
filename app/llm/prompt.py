def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c['chunk_text']}"
        for i, c in enumerate(chunks, 1)
    )


def build_prompt(query: str, context: str) -> str:
    return f"""
You are a STRICT document question-answering system.

Rules you MUST follow:
- Use the provided context.
- Every answer MUST include at least one citation number.
- If no citation can be given, return:
  {{
    "answer": "Insufficient information",
    "citations": [],
    "confidence": 0.0
  }}

Return ONLY valid JSON.

Question:
{query}

Context:
{context}
"""
