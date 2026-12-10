import uuid

import streamlit as st

from backend.rag_pipeline import answer_question
from backend.vector_store import VectorStore
from database.db import Database
from frontend.chat import render_sources
from frontend.document_library import render_document_library
from frontend.sidebar import render_sidebar
from frontend.upload import process_document


st.set_page_config(page_title="DocuNest-AI", layout="wide")
st.title("DocuNest-AI")
st.caption("Local-first grounded document assistant")

db = Database()
store = VectorStore()
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

uploads, process = render_sidebar()
if process:
    if not uploads:
        st.sidebar.warning("Choose at least one document.")
    else:
        for uploaded in uploads:
            try:
                with st.sidebar.status(f"Processing {uploaded.name}"):
                    result = process_document(uploaded, db, store)
                st.sidebar.success(
                    f"Indexed {result['doc_name']} ({result['chunk_count']} chunks)"
                )
            except Exception as exc:
                st.sidebar.error(str(exc))

documents = db.list_documents()
selected_ids = render_document_library(documents, db, store)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"])

question = st.chat_input("Ask a question about the uploaded documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    db.add_chat(st.session_state.conversation_id, "user", question)
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            result = answer_question(question, db, store, doc_ids=selected_ids or None)
            st.markdown(result["answer"])
            render_sources(result["sources"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
            db.add_chat(st.session_state.conversation_id, "assistant", result["answer"])
        except RuntimeError as exc:
            st.error(str(exc))
