def rewrite_for_document_context(query: str) -> str:
    subject = query.replace("Who was", "").replace("Who is", "").strip(" ?")
    return f"What does the document mention about {subject}?"
