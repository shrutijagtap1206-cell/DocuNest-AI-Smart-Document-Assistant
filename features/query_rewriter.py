from backend.llm import generate_text


def rewrite_query(question: str, history: list[dict] | None = None) -> str:
    """Rewrite a follow-up question as a standalone retrieval query."""
    history_text = "\n".join(
        f"{item['role']}: {item['content']}" for item in (history or [])[-4:]
    )
    prompt = (
        "Rewrite the final question as one standalone search query. "
        "Return only the query.\n\n"
        f"History:\n{history_text}\n\nQuestion: {question}"
    )
    return generate_text(prompt).strip() or question
