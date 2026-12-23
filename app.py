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
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #e9edf5;
    }
    [data-testid="stHeader"] { display: none; }
    [data-testid="stSidebar"] {
        background: #f5f6fb;
        border-right: 1px solid #e8ebf2;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1.25rem;
    }
    .main .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3 { letter-spacing: -0.035em; }
    .workspace-hero {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 0.25rem 0 1.5rem;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 3.25rem;
        height: 3.25rem;
        flex: 0 0 3.25rem;
        border-radius: 1rem;
        background: linear-gradient(135deg, #5b62e8, #7976f2);
        color: #fff;
        font-size: 1.5rem;
        font-weight: 750;
        box-shadow: 0 8px 20px #5b62e833;
    }
    .workspace-hero h1 {
        margin: 0;
        color: #171a2b;
        font-size: clamp(1.75rem, 3vw, 2.45rem);
        line-height: 1.15;
    }
    .workspace-hero p { margin: 0.35rem 0 0; color: #687087; }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin: 0.1rem 0 1rem;
    }
    .sidebar-brand .brand-mark {
        width: 2.5rem;
        height: 2.5rem;
        flex-basis: 2.5rem;
        border-radius: 0.75rem;
        font-size: 1.1rem;
    }
    .eyebrow {
        color: #6269d9;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .privacy-card, .empty-card {
        border: 1px solid #e7e9f2;
        border-radius: 1rem;
        background: #fff;
        box-shadow: 0 8px 28px #20284a0a;
    }
    .privacy-card {
        display: flex;
        gap: 0.85rem;
        align-items: flex-start;
        margin: 0 0 1.75rem;
        padding: 1rem 1.15rem;
    }
    .privacy-dot {
        width: 0.6rem;
        height: 0.6rem;
        flex: 0 0 0.6rem;
        margin-top: 0.35rem;
        border-radius: 50%;
        background: #7a7ee8;
    }
    .privacy-card strong { display: block; color: #272b42; }
    .privacy-card p { margin: 0.2rem 0 0; color: #697087; font-size: 0.88rem; }
    .empty-card { padding: clamp(1.5rem, 4vw, 2.75rem); text-align: center; }
    .empty-card h2 { margin: 0.45rem 0; color: #20233a; }
    .empty-card p { max-width: 36rem; margin: 0.5rem auto; color: #697087; }
    .empty-steps {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 1.25rem;
    }
    .empty-steps span {
        padding: 0.45rem 0.75rem;
        border: 1px solid #e8eaf2;
        border-radius: 999px;
        color: #515875;
        font-size: 0.84rem;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] {
        width: 100%;
        margin: 0.6rem 0 0.2rem;
        padding: 0.55rem 0.65rem;
        border: 1px solid #e3e6f0;
        border-radius: 0.65rem;
        background: #fff;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label {
        width: 100%;
        color: #343951;
        font-size: 0.85rem;
        font-weight: 600;
        overflow-wrap: anywhere;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #dfe3ed;
        border-radius: 1rem;
        background: #fff;
        color: #20233a;
        box-shadow: 0 5px 18px #20284a0a;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        color: #20233a;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        border-color: #d7dcff;
        background: #edf0ff;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: #fff;
    }
    [data-testid="stChatInput"] {
        border: 1px solid #dfe3ed;
        border-radius: 1rem;
        background: #fff;
        box-shadow: 0 6px 22px #20284a12;
    }
    [data-testid="stChatInput"] textarea {
        color: #20233a;
        -webkit-text-fill-color: #20233a;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #687087;
        -webkit-text-fill-color: #687087;
        opacity: 1;
    }
    .stButton button { border-radius: 0.7rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="workspace-hero">
      <div class="brand-mark">D</div>
      <div>
        <div class="eyebrow">DOCUNEST AI WORKSPACE</div>
        <h1>Make sense of every document.</h1>
        <p>Upload your files, ask questions, and explore answers grounded in your documents.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if settings.is_deploy:
    st.markdown(
        """
        <div class="privacy-card">
          <div class="privacy-dot"></div>
          <div>
            <strong>Temporary workspace</strong>
            <p>Uploads are deleted when your session ends. Document text is sent to a
            third-party AI provider to answer questions. Do not upload confidential files.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif settings.llm_provider == "hosted":
    st.markdown(
        """
        <div class="privacy-card">
          <div class="privacy-dot"></div>
          <div>
            <strong>Hosted AI is enabled</strong>
            <p>Document text is sent to your configured AI provider to answer questions.
            Do not upload confidential files.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="privacy-card">
          <div class="privacy-dot"></div>
          <div>
            <strong>Your local workspace</strong>
            <p>Documents are stored in this app's local storage and questions use your configured model.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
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

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <div class="brand-mark">D</div>
      <div><strong>DocuNest</strong><br><span>Document workspace</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if settings.is_deploy:
    st.sidebar.caption(
        f"Limits: {settings.max_file_mb} MB, {settings.max_pages} pages, "
        f"{settings.max_docs} docs, {st.session_state.question_count}/{settings.max_questions} questions"
    )
    if not settings.llm_api_key or not settings.llm_base_url or not settings.llm_model:
        st.sidebar.error("Hosted LLM settings are incomplete. Configure secrets to ask questions.")

if st.sidebar.button("New chat"):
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

st.sidebar.subheader("Document tools")
if settings.is_deploy:
    st.sidebar.caption("Long documents are analyzed from the beginning of the file.")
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

if not st.session_state.messages:
    if documents:
        empty_title = "Your documents are ready"
        empty_text = "Ask a question to find details, compare information, or get a concise explanation."
        empty_step = "Choose documents in the sidebar"
    else:
        empty_title = "Start with a document"
        empty_text = "Add a PDF, DOCX, or TXT file from the sidebar, then ask questions and explore cited answers."
        empty_step = "Upload a file"
    st.markdown(
        f"""
        <div class="empty-card">
          <div class="eyebrow">YOUR AI DOCUMENT ASSISTANT</div>
          <h2>{empty_title}</h2>
          <p>{empty_text}</p>
          <div class="empty-steps">
            <span>{empty_step}</span><span>Ask in natural language</span><span>Review cited answers</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
