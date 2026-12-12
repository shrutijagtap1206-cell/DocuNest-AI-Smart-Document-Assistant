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
removal, logging in `storage/docunest.log`, deploy-mode notes, and deployment setup.

## Phase 6
The **Analyze** sidebar supports sentiment, editable-label classification,
and translation. Translation preserves page references and warns that a 1.5B
model may produce lower-quality translations. Classification categories are
stored in SQLite and available in the document category filter.

## Deployment (Local and Streamlit Community Cloud)

DocuNest-AI supports two runtime modes controlled by `APP_MODE`:

| Setting / Behavior | `APP_MODE=local` (default) | `APP_MODE=deploy` (Streamlit Cloud) |
| --- | --- | --- |
| LLM Provider | `LLM_PROVIDER=ollama` (`http://localhost:11434`) | `LLM_PROVIDER=hosted` (OpenAI-compatible HTTPS `/chat/completions`) |
| Storage | Persistent `storage/` (`docunest.db`, `uploads/`, `vector_store/`) | Temporary per-session folder `<temp>/docunest/<session_id>/` (auto-cleaned after 2 hours) |
| OCR / Reranker | `ENABLE_OCR=true`, `ENABLE_RERANKER=true` | `ENABLE_OCR=false`, `ENABLE_RERANKER=false` |
| Guardrails | None | `MAX_FILE_MB=20`, `MAX_PAGES=200`, `MAX_DOCS=5`, `MAX_QUESTIONS=10` |

### Environment Variables & Secrets Precedence
Configuration is read in order: `st.secrets` -> environment variables -> `.env` -> defaults.
- `APP_MODE`: `local` (default) or `deploy`; any other value raises an error
- `LLM_PROVIDER`: `ollama` (default in local) or `hosted` (default in deploy)
- `LLM_BASE_URL`: Hosted OpenAI-compatible base URL (for example `https://api.groq.com/openai/v1`)
- `LLM_MODEL`: Hosted model ID (or Ollama model locally)
- `LLM_API_KEY`: Hosted provider API key (never commit this to Git)
- `LLM_TIMEOUT`: Request timeout in seconds (default `60`)
- `LLM_MAX_OUTPUT_TOKENS`: Maximum hosted response tokens (default `600`)
- `LLM_REASONING_EFFORT`: `low`, `medium`, or `high`; defaults to `low` for `openai/gpt-oss` models
- `ANALYZE_MAX_CHARS`: Deploy analysis input limit (default `3000`)
- `OLLAMA_MODEL`, `OLLAMA_BASE_URL`: Local Ollama defaults (`qwen2.5:1.5b-instruct`, `http://localhost:11434`)
- `EMBEDDING_MODEL`: `sentence-transformers/all-MiniLM-L6-v2`
- `CHUNK_SIZE` (`800`), `CHUNK_OVERLAP` (`100`), `TOP_K` (`8`)
- `MAX_FILE_MB` (`20`), `MAX_PAGES` (`200`), `MAX_DOCS` (`5`), `MAX_QUESTIONS` (`10`)
- `ENABLE_OCR`, `ENABLE_RERANKER`: Feature flags (`true` locally, `false` in deploy)

### Document Analysis tools
Choose a document and an operation in the sidebar: **Sentiment** summarizes tone with page-cited quotes, **Classify** assigns and saves a category from your labels, and **Translate** translates the document page by page. Hosted sentiment and classification request JSON output; GPT-OSS uses low reasoning effort by default, and analysis calls allow up to 1,200 output tokens.

### Hosted Provider Choice (OpenAI-Compatible)
The app contains no provider-specific code and works with any OpenAI-compatible `/chat/completions` endpoint.
- **Recommended free-tier candidate — Groq (`https://api.groq.com/openai/v1`)**: Offers a no-card Free Plan for prototyping with open-weight models (such as `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b`). Typical Free Plan limits are ~30 RPM, ~1,000 RPD, ~8,000 TPM, and ~200,000 TPD per organization (check `console.groq.com/settings/limits` and `GET /models` for current active model IDs and terms).
- **Note on Hugging Face Inference Providers (`router.huggingface.co/v1`)**: Currently has no permanent free tier ($0 allowance on free accounts; requires PRO or prepaid credits, returning HTTP 402 without credits).

### Secrets Format (`.streamlit/secrets.toml`)
See [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example). Never commit `.streamlit/secrets.toml`:
```toml
APP_MODE = "deploy"
LLM_PROVIDER = "hosted"
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-20b"
LLM_API_KEY = "<paste-your-groq-key-here>"
```

### Local Deploy-Mode Check
```bash
# Windows PowerShell
$env:APP_MODE="deploy"
$env:LLM_PROVIDER="hosted"
$env:LLM_BASE_URL="https://api.groq.com/openai/v1"
$env:LLM_MODEL="openai/gpt-oss-20b"
$env:LLM_API_KEY="your-key-here"
python -m streamlit run app.py
```

### Deploy to Streamlit Community Cloud
1. Push your repository to GitHub (`shrutijagtap1206-cell/DocuNest-AI-Smart-Document-Assistant`, branch `main`).
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
3. Select repository `shrutijagtap1206-cell/DocuNest-AI-Smart-Document-Assistant`, branch `main`, main file `app.py`.
4. Open **Advanced settings**, select **Python 3.11**, and paste your secrets TOML (with your real `LLM_API_KEY`) into **Secrets**.
5. Click **Deploy** and open **Manage app** to monitor build and startup logs (`requirements.txt` uses the PyTorch CPU wheel index to keep the image small).

### Known Cloud Deploy Limits
- **Idle sleep**: Streamlit Community Cloud apps sleep after inactivity and take a few seconds to wake up.
- **Limited memory**: Community Cloud containers have limited RAM; the CPU embedding model is shared via `st.cache_resource` and reranker/OCR are disabled by default.
- **Temporary storage**: Uploads, SQLite, and FAISS indexes live only in per-session temp folders and are deleted on restart or after 2 hours of inactivity.
- **LLM quota & rate limits**: Free hosted tiers enforce strict requests/tokens-per-minute and daily limits (`429` errors).
- **Shared free quota**: Groq limits are shared by all visitors.
- **Privacy**: In deploy mode, document excerpts are sent to the configured third-party LLM provider; do not upload confidential documents.

### Retrieval Evaluation
For the TOP_K, chunk-size, and document-diversity comparison, first index local copies of the evaluation documents while running in local mode with Ollama. Then run:
```powershell
$env:APP_MODE="local"
$env:LLM_PROVIDER="ollama"
python -m evaluation.run_retrieval_matrix
```
The matrix writes its measured hit-rate@k and answer-correctness table to `evaluation/reports/retrieval_matrix.md`. Public app uploads are isolated per session and are not available to this local evaluation runner.

### Development Dependencies
Install test and lint tools locally with:
```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python -m ruff check .
```
