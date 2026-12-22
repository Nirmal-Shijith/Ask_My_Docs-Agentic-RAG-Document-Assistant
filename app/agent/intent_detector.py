def is_definition_query(query: str) -> bool:
    query = query.lower().strip()
    return query.startswith("who is") or query.startswith("who was")
