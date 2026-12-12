from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
VECTOR_DIR = STORAGE_DIR / "vector_store"
DB_PATH = STORAGE_DIR / "docunest.db"


def _load_secrets_mapping() -> dict[str, str]:
    """Safely read Streamlit secrets once without failing when no secrets file exists."""
    try:
        import streamlit as st

        return {str(k): "" if v is None else str(v) for k, v in st.secrets.items()}
    except Exception:
        return {}


def _get_config(key: str, default: str = "", secrets: dict[str, str] | None = None) -> str:
    """Read config with precedence: st.secrets -> env vars -> .env -> default."""
    if secrets and key in secrets and secrets[key] != "":
        return secrets[key]
    env_val = os.getenv(key)
    if env_val is not None and env_val != "":
        return env_val
    return default


def _get_bool(key: str, default: bool, secrets: dict[str, str] | None = None) -> bool:
    raw = _get_config(key, "", secrets)
    if not raw:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(key: str, default: int, secrets: dict[str, str] | None = None) -> int:
    raw = _get_config(key, "", secrets)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    app_mode: str
    llm_provider: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout: int
    ollama_model: str
    ollama_base_url: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_file_mb: int
    max_pages: int
    max_docs: int
    max_questions: int
    llm_max_output_tokens: int
    llm_reasoning_effort: str
    analyze_max_chars: int
    enable_ocr: bool
    enable_reranker: bool

    @property
    def is_deploy(self) -> bool:
        return self.app_mode == "deploy"


def load_settings() -> Settings:
    """Load application settings with st.secrets -> env -> .env -> defaults precedence."""
    load_dotenv(override=False)
    secrets = _load_secrets_mapping()
    app_mode = _get_config("APP_MODE", "local", secrets).strip().lower()
    if app_mode not in {"local", "deploy"}:
        raise ValueError("APP_MODE must be 'local' or 'deploy'")
    is_deploy = app_mode == "deploy"

    ollama_model = _get_config("OLLAMA_MODEL", "qwen2.5:1.5b-instruct", secrets)
    ollama_base_url = _get_config("OLLAMA_BASE_URL", "http://localhost:11434", secrets)

    llm_provider = _get_config(
        "LLM_PROVIDER", "hosted" if is_deploy else "ollama", secrets
    ).strip().lower()
    llm_base_url = _get_config(
        "LLM_BASE_URL",
        "https://api.groq.com/openai/v1" if is_deploy else ollama_base_url,
        secrets,
    )
    llm_model = _get_config(
        "LLM_MODEL",
        "openai/gpt-oss-20b" if is_deploy else ollama_model,
        secrets,
    )
    reasoning_default = (
        "low" if llm_model.lower().startswith("openai/gpt-oss") else ""
    )
    reasoning_effort = _get_config(
        "LLM_REASONING_EFFORT", reasoning_default, secrets
    ).strip().lower()
    if reasoning_effort not in {"", "low", "medium", "high"}:
        reasoning_effort = ""

    return Settings(
        app_mode=app_mode,
        llm_provider=llm_provider,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=_get_config("LLM_API_KEY", "", secrets),
        llm_timeout=_get_int("LLM_TIMEOUT", 60, secrets),
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        embedding_model=_get_config(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2", secrets
        ),
        chunk_size=_get_int("CHUNK_SIZE", 800, secrets),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 100, secrets),
        top_k=_get_int("TOP_K", 8, secrets),
        max_file_mb=_get_int("MAX_FILE_MB", 20, secrets),
        max_pages=_get_int("MAX_PAGES", 200, secrets),
        max_docs=_get_int("MAX_DOCS", 5, secrets),
        max_questions=_get_int("MAX_QUESTIONS", 10 if is_deploy else 0, secrets),
        llm_max_output_tokens=_get_int("LLM_MAX_OUTPUT_TOKENS", 600, secrets),
        llm_reasoning_effort=reasoning_effort,
        analyze_max_chars=_get_int(
            "ANALYZE_MAX_CHARS", 3000 if is_deploy else 0, secrets
        ),
        enable_ocr=_get_bool("ENABLE_OCR", not is_deploy, secrets),
        enable_reranker=_get_bool("ENABLE_RERANKER", not is_deploy, secrets),
    )


settings = load_settings()

if not settings.is_deploy:
    for directory in (STORAGE_DIR, UPLOAD_DIR, VECTOR_DIR):
        directory.mkdir(parents=True, exist_ok=True)
