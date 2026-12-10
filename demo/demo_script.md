# Demo Script

1. Start Ollama: `ollama serve`
2. Pull the model in a separate terminal: `ollama pull qwen2.5:1.5b-instruct`.
3. Run `python -m streamlit run app.py`.
4. Upload a PDF, DOCX, or TXT file and process it.
5. Ask one answerable question and expand **Show Sources**.
6. Ask a question absent from the document and demonstrate the not-found fallback.
7. Upload a second document and verify document-filtered cross-document citations.
