import os
import uuid

import streamlit as st

from backend.rag_pipeline import answer_question
from backend.logging_setup import configure_logging
from backend.session_storage import (
    cleanup_expired_sessions,
    clear_session_data,
    get_session_paths,
)
from backend.vector_store import VectorStore
from config.settings import settings
from database.db import Database
from frontend.chat import render_sources
from frontend.document_library import render_document_library
from frontend.sidebar import render_sidebar
from frontend.upload import process_document
from features.document_classifier import classify_document
from features.sentiment_analyzer import analyze_sentiment
from features.translator import translate_pages


st.set_page_config(page_title="DocuNest-AI", layout="wide")
st.title("DocuNest-AI")
st.caption("Local-first grounded document assistant")

if settings.is_deploy:
    st.info("Deploy mode: uploads are temporary and deleted when your session ends.")
    st.warning(
        "Text from your documents is sent to a third-party LLM provider to generate answers. "
        "Do not upload confidential documents."
    )

if "session_id" not in st.session_state:
    if settings.is_deploy:
        cleanup_expired_sessions()
    st.session_state.session_id = str(uuid.uuid4())

session_paths = get_session_paths(st.session_state.session_id, settings.is_deploy)
if settings.is_deploy and session_paths.root.exists():
    os.utime(session_paths.root, None)

logger = configure_logging(session_paths.log_dir, enable_file=not settings.is_deploy)

db = Database(session_paths.db_path)
store = VectorStore(session_paths.vector_dir)
if store.ensure_synced(db):
    logger.info("Rebuilt FAISS index to sync with SQLite chunks.")
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "question_count" not in st.session_state:
    st.session_state.question_count = 0

st.sidebar.caption(
    f"Mode: `{settings.app_mode}` | Provider: `{settings.llm_provider}` | "
    f"Model: `{settings.llm_model or 'unconfigured'}`"
)
if settings.is_deploy:
    st.sidebar.caption(
        f"Limits: {settings.max_file_mb} MB, {settings.max_pages} pages, "
        f"{settings.max_docs} docs, {st.session_state.question_count}/{settings.max_questions} questions"
    )
    if not settings.llm_api_key or not settings.llm_base_url or not settings.llm_model:
        st.sidebar.error("Hosted LLM settings are incomplete. Configure secrets to ask questions.")

if st.sidebar.button("New Conversation"):
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.rerun()

if settings.is_deploy and st.sidebar.button("Clear my data"):
    clear_session_data(session_paths)
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.question_count = 0
    st.rerun()

uploads, process = render_sidebar()
if process:
    if not uploads:
        st.sidebar.warning("Choose at least one document.")
    else:
        for uploaded in uploads:
            try:
                with st.sidebar.status(f"Processing {uploaded.name}"):
                    result = process_document(
                        uploaded,
                        db,
                        store,
                        upload_dir=session_paths.uploads_dir,
                        max_file_mb=settings.max_file_mb if settings.is_deploy else None,
                        max_pages=settings.max_pages if settings.is_deploy else None,
                        max_docs=settings.max_docs if settings.is_deploy else None,
                    )
                st.sidebar.success(
                    f"Indexed {result['doc_name']} ({result['chunk_count']} chunks)"
                )
            except Exception as exc:
                st.sidebar.error(str(exc))

documents = db.list_documents()
selected_ids = render_document_library(documents, db, store)

st.sidebar.subheader("Analyze")
if settings.is_deploy:
    st.sidebar.caption("Deploy mode analyses only the first part of the document.")
analysis = st.sidebar.selectbox("Analysis", ["None", "Sentiment", "Classify", "Translate"])
analysis_doc_name = st.sidebar.selectbox(
    "Document",
    [doc["doc_name"] for doc in documents],
    disabled=not documents or analysis == "None",
) if documents else None

if analysis != "None" and analysis_doc_name:
    analysis_doc = next(doc for doc in documents if doc["doc_name"] == analysis_doc_name)
    chunk_rows = db.get_document_chunks(analysis_doc["doc_id"])
    pages = {}
    for chunk in chunk_rows:
        pages.setdefault(chunk["page"], [])
        pages[chunk["page"]].append(chunk["text"])
    page_rows = [{"page": page, "text": "\n".join(parts)} for page, parts in sorted(pages.items())]

    if analysis == "Sentiment" and st.sidebar.button("Run Sentiment"):
        try:
            result = analyze_sentiment(page_rows)
            st.sidebar.success(f"{result.tone.title()}: {result.reason}")
            for quote in result.supporting_quotes:
                st.sidebar.caption(f"Page {quote.page}: {quote.quote}")
        except Exception as exc:
            st.sidebar.error(str(exc))

    if analysis == "Classify":
        labels_text = st.sidebar.text_input(
            "Labels",
            "invoice, contract, research paper, email, manual, report",
        )
        if st.sidebar.button("Run Classification"):
            labels = [label.strip() for label in labels_text.split(",") if label.strip()]
            try:
                result = classify_document("\n".join(row["text"] for row in page_rows), labels)
                db.set_category(analysis_doc["doc_id"], result.category)
                st.sidebar.success(
                    f"{result.category} ({result.confidence:.0%}): {result.reason}"
                )
                st.rerun()
            except Exception as exc:
                st.sidebar.error(str(exc))

    if analysis == "Translate":
        language = st.sidebar.selectbox("Language", ["English", "Hindi", "Marathi"])
        if st.sidebar.button("Translate"):
            try:
                result = translate_pages(page_rows, language)
                for page in result.pages:
                    st.sidebar.markdown(f"**Page {page.page}**")
                    st.sidebar.write(page.text)
                st.sidebar.warning(result.warning)
            except Exception as exc:
                st.sidebar.error(str(exc))

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"])

question = st.chat_input("Ask a question about the uploaded documents")
if question:
    if settings.is_deploy and st.session_state.question_count >= settings.max_questions:
        st.error(
            f"Question limit reached ({settings.max_questions} questions per deploy session). "
            "Click 'Clear my data' in the sidebar to start a new session."
        )
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        db.add_chat(st.session_state.conversation_id, "user", question)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if documents and not selected_ids:
                st.warning(
                    "No documents are selected. Select at least one document in the Document Library sidebar."
                )
            else:
                try:
                    if settings.is_deploy:
                        st.session_state.question_count += 1
                    with st.spinner("Searching your documents and generating an answer..."):
                        result = answer_question(question, db, store, doc_ids=selected_ids)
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
                except Exception as exc:
                    logger.error("RAG request failed: %s", exc)
                    st.error(f"Error: {exc}")
