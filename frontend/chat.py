import streamlit as st


def render_sources(sources: list[dict]) -> None:
    with st.expander("Show Sources"):
        for source in sources:
            st.markdown(
                f"**{source['doc_name']} — page {source['page']}**"
            )
            st.caption(source["text"][:500])
