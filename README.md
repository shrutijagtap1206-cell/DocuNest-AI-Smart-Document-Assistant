# DocuNest-AI-Smart-Document-Assistant
DocuNest-AI is a local-first, generic multi-document RAG assistant for PDF, DOCX, and TXT files.

## Stack
- Python, Streamlit
- LangChain text splitters/prompts
- Sentence Transformers all-MiniLM-L6-v2
- FAISS CPU vector search
- Ollama
- SQLite

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:1.5b-instruct
streamlit run app.py
```
