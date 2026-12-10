import streamlit as st
from backend.vector_store import VectorStore
from database.db import Database


def render_document_library(documents: list[dict], db: Database, store: VectorStore) -> list[str]:
    if not documents:
        return []
    st.sidebar.subheader("Document Library")
    selected_names = st.sidebar.multiselect(
        "Search selected documents",
        [doc["doc_name"] for doc in documents],
        default=[doc["doc_name"] for doc in documents],
    )
    name_to_id = {doc["doc_name"]: doc["doc_id"] for doc in documents}
    selected_ids = [name_to_id[name] for name in selected_names]

    categories = sorted(
        {doc["category"] for doc in documents if doc.get("category")}
    )
    category_filter = st.sidebar.selectbox(
        "Filter by category",
        ["All"] + categories,
    )
    if category_filter != "All":
        selected_ids = [
            doc["doc_id"]
            for doc in documents
            if doc.get("category") == category_filter
        ]

    for doc in documents:
        cols = st.sidebar.columns([4, 1])
        cols[0].caption(doc["doc_name"])
        if cols[1].button("Remove", key=f"remove-{doc['doc_id']}"):
            db.remove_document(doc["doc_id"])
            store.rebuild(db)
            st.rerun()
    return selected_ids
