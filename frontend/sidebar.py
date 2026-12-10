import streamlit as st


def render_sidebar() -> list:
    st.sidebar.header("Upload Your Document")
    files = st.sidebar.file_uploader(
        "Choose PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    process = st.sidebar.button("Process Document")
    return files or [], process
