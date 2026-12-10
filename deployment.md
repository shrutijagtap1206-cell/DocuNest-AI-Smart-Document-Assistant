# Deployment Notes

The Streamlit application is designed for a local Windows or Linux laptop.
Streamlit Community Cloud cannot connect to a local Ollama server, so a public
deployment must use a separately hosted, user-configured Ollama-compatible
inference endpoint or a clearly separated alternative inference adapter.
No free-unlimited public service is guaranteed.

Before publishing, verify licenses for Ollama, the selected model, Sentence
Transformers, FAISS, Streamlit, and third-party reranker models.
