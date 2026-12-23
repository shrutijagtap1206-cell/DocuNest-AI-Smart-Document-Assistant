import streamlit as st


def render_sidebar() -> list:
    st.sidebar.subheader("Add documents")
    files = st.sidebar.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    process = st.sidebar.button("Submit", use_container_width=True)
    return files or [], process
