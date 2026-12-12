from backend.llm import generate_answer
from backend.retriever import retrieve
from backend.vector_store import VectorStore
from config.settings import settings
from database.db import Database


def answer_question(
    question: str,
    db: Database,
    store: VectorStore,
    top_k: int | None = None,
    doc_ids: list[str] | None = None,
    diverse: bool = True,
) -> dict:
    """Run retrieval and generation and return answer plus sources."""
    sources = retrieve(
        question,
        db,
        store,
        top_k or settings.top_k,
        doc_ids,
        diverse=diverse,
    )
    if not sources:
        return {
            "answer": "I could not find this in the document.",
            "sources": [],
        }
    answer = generate_answer(sources, question)
    return {"answer": answer, "sources": sources}
