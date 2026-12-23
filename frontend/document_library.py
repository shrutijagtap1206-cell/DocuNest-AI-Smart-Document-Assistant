from pathlib import Path

import streamlit as st
from backend.vector_store import VectorStore
from database.db import Database


def render_document_library(documents: list[dict], db: Database, store: VectorStore) -> list[str]:
    if not documents:
        return []
    st.sidebar.subheader("Your documents")
    categories = sorted(
        {doc["category"] for doc in documents if doc.get("category")}
    )
    category_filter = st.sidebar.selectbox(
        "Filter by category",
        ["All"] + categories,
    )
    visible_documents = (
        documents
        if category_filter == "All"
        else [doc for doc in documents if doc.get("category") == category_filter]
    )

    st.sidebar.caption("Select the documents to use in chat")
    selected_ids = []
    for doc in visible_documents:
        if st.sidebar.checkbox(
            doc["doc_name"],
            value=True,
            key=f"use-{doc['doc_id']}",
        ):
            selected_ids.append(doc["doc_id"])
        if st.sidebar.button(
            "Remove",
            key=f"remove-{doc['doc_id']}",
            use_container_width=True,
        ):
            db.remove_document(doc["doc_id"])
            if doc.get("file_path"):
                Path(doc["file_path"]).unlink(missing_ok=True)
            store.rebuild(db)
            st.rerun()
    return selected_ids
