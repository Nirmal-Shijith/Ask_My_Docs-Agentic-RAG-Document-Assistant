def expand_query(query: str) -> list[str]:
    return [
        query,
        query.replace("Who was", "").strip(),
        f"{query} mentioned in the document",
        f"Background of {query}"
    ]
