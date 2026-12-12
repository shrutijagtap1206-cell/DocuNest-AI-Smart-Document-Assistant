from html import escape
from pathlib import Path

import streamlit as st
from backend.vector_store import VectorStore
from database.db import Database


def render_document_library(documents: list[dict], db: Database, store: VectorStore) -> list[str]:
    if not documents:
        return []
    st.sidebar.subheader("Your documents")
    id_to_name = {doc["doc_id"]: doc["doc_name"] for doc in documents}
    all_ids = [doc["doc_id"] for doc in documents]
    selected_ids = st.sidebar.multiselect(
        "Use these documents in chat",
        all_ids,
        default=all_ids,
        format_func=lambda doc_id: id_to_name.get(doc_id, doc_id),
    )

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
        doc_name = escape(doc["doc_name"], quote=True)
        st.sidebar.markdown(
            f'<div class="document-name" title="{doc_name}">{doc_name}</div>',
            unsafe_allow_html=True,
        )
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
