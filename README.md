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
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Linux/macOS
cp .env.example .env
# Windows PowerShell
Copy-Item .env.example .env

# Install Ollama separately, then verify it is running
ollama pull qwen2.5:1.5b-instruct
python -m streamlit run app.py
```

## Try Phase 1
1. Start Ollama in a separate terminal: `ollama serve`
2. Pull the model: `ollama pull qwen2.5:1.5b-instruct`
3. Upload a PDF in the sidebar and press **Process Document**.
4. Ask a question in the chat. Expand **Show Sources** to verify document/page citations.

## Phase 2
Upload multiple PDF, DOCX, or TXT files together. Use **Document Library** to
search all or selected documents. Citations include the source file and page.

## Phase 3 evaluation
After indexing the documents referenced by the evaluation dataset, run
`python -m evaluation.run_evaluation`. This queries the local RAG pipeline;
results are written to `evaluation/reports/results.csv` and
`evaluation/reports/report.md`.

## Phase 4 advanced features
Use the feature modules under `features/` for summarization, key-point extraction,
document comparison, quiz generation, structured extraction, version diff, OCR,
cross-encoder reranking, and standalone query rewriting.

## Phase 5
The app includes persistent chat history, document-level filters, document
removal, logging in `storage/docunest.log`, demo steps, and deployment notes.

## Phase 6
The **Analyze** sidebar supports sentiment, editable-label classification,
and translation. Translation preserves page references and warns that a 1.5B
model may produce lower-quality translations. Classification categories are
stored in SQLite and available in the document category filter.
