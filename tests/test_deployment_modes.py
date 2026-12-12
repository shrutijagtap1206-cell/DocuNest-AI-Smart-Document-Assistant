import io
from pathlib import Path
import time

from pypdf import PdfWriter
import pytest
import requests

from backend.embeddings import embed_texts
from backend.llm import generate_answer, generate_text
from backend.retriever import retrieve
from backend.session_storage import cleanup_expired_sessions, get_session_paths
from backend.vector_store import VectorStore
from config.settings import Settings, load_settings
from database.db import Database
from frontend.upload import process_document


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getbuffer(self) -> memoryview:
        return memoryview(self._data)


class _MockResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict,
        text: str = "",
        headers: dict | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self) -> dict:
        return self._payload


def _deploy_settings(**overrides) -> Settings:
    defaults = dict(
        app_mode="deploy",
        llm_provider="hosted",
        llm_base_url="https://api.example.com/openai/v1",
        llm_model="test-model",
        llm_api_key="test-secret-key",
        llm_timeout=15,
        ollama_model="qwen2.5:1.5b-instruct",
        ollama_base_url="http://localhost:11434",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=100,
        top_k=4,
        max_file_mb=20,
        max_pages=200,
        max_docs=5,
        max_questions=30,
        llm_max_output_tokens=600,
        llm_reasoning_effort="",
        analyze_max_chars=3000,
        enable_ocr=False,
        enable_reranker=False,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_hosted_provider_success(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.llm.settings",
        _deploy_settings(llm_reasoning_effort="low"),
    )
    captured = {}

    def _mock_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": "Grounded answer from context."}}]},
        )

    monkeypatch.setattr("backend.llm.requests.post", _mock_post)
    answer = generate_answer(
        [{"doc_name": "doc.txt", "page": 1, "text": "Facts here."}],
        "What is here?",
    )
    assert answer == "Grounded answer from context."
    assert captured["url"] == "https://api.example.com/openai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-secret-key"
    assert captured["json"]["model"] == "test-model"
    assert captured["json"]["reasoning_effort"] == "low"
    assert captured["json"]["max_tokens"] == 600
    assert captured["timeout"] == 15


def test_hosted_analysis_uses_larger_output_budget(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.llm.settings",
        _deploy_settings(llm_reasoning_effort="low"),
    )
    captured = {}

    def _mock_post(_url, headers=None, json=None, timeout=None):
        captured["body"] = json
        return _MockResponse(200, {"choices": [{"message": {"content": "Analysis result."}}]})

    monkeypatch.setattr("backend.llm.requests.post", _mock_post)

    result = generate_text(
        "Analyze this document.",
        max_output_tokens=1200,
        json_mode=True,
    )

    assert result == "Analysis result."
    assert captured["body"]["max_tokens"] == 1200
    assert captured["body"]["reasoning_effort"] == "low"
    assert captured["body"]["response_format"] == {"type": "json_object"}


def test_hosted_empty_response_explains_output_limit(monkeypatch) -> None:
    monkeypatch.setattr("backend.llm.settings", _deploy_settings())
    monkeypatch.setattr(
        "backend.llm.requests.post",
        lambda *_args, **_kwargs: _MockResponse(
            200,
            {
                "choices": [
                    {"message": {"content": ""}, "finish_reason": "length"}
                ]
            },
        ),
    )

    with pytest.raises(RuntimeError, match="output limit was reached"):
        generate_text("Analyze this document.")


def test_ollama_analysis_requests_json_format(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.llm.settings",
        _deploy_settings(app_mode="local", llm_provider="ollama"),
    )
    captured = {}

    def _mock_post(_url, json=None, timeout=None):
        captured["body"] = json
        return _MockResponse(200, {"response": '{"tone":"neutral"}'})

    monkeypatch.setattr("backend.llm.requests.post", _mock_post)

    result = generate_text("Analyze this document.", json_mode=True)

    assert result == '{"tone":"neutral"}'
    assert captured["body"]["format"] == "json"


@pytest.mark.parametrize(
    ("status_code", "payload", "expected"),
    [
        (401, {"error": "invalid"}, "401 Unauthorized"),
        (429, {"error": "rate limit"}, "429"),
        (503, {"error": "unavailable"}, "503"),
        (200, {"choices": [{"message": {"content": "   "}}]}, "empty response"),
    ],
)
def test_hosted_provider_error_mapping(monkeypatch, status_code, payload, expected) -> None:
    monkeypatch.setattr("backend.llm.settings", _deploy_settings())
    monkeypatch.setattr(
        "backend.llm.requests.post",
        lambda *_a, **_kw: _MockResponse(status_code, payload),
    )

    with pytest.raises(RuntimeError, match=expected):
        generate_answer(
            [{"doc_name": "doc.txt", "page": 1, "text": "Facts."}],
            "Question?",
        )


def test_hosted_provider_timeout(monkeypatch) -> None:
    monkeypatch.setattr("backend.llm.settings", _deploy_settings())

    def _timeout(*_a, **_kw):
        raise requests.Timeout("timed out")

    monkeypatch.setattr("backend.llm.requests.post", _timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        generate_answer(
            [{"doc_name": "doc.txt", "page": 1, "text": "Facts."}],
            "Question?",
        )


def test_invalid_app_mode_raises(monkeypatch) -> None:
    monkeypatch.setattr("config.settings.load_dotenv", lambda **_kw: False)
    monkeypatch.setattr("config.settings._load_secrets_mapping", lambda: {})
    monkeypatch.setenv("APP_MODE", "staging")

    with pytest.raises(ValueError, match="APP_MODE must be 'local' or 'deploy'"):
        load_settings()


def test_gpt_oss_defaults_to_low_reasoning_effort(monkeypatch) -> None:
    monkeypatch.setattr("config.settings.load_dotenv", lambda **_kwargs: False)
    monkeypatch.setattr("config.settings._load_secrets_mapping", lambda: {})
    monkeypatch.setenv("APP_MODE", "deploy")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)

    assert load_settings().llm_reasoning_effort == "low"


def test_429_retries_once_and_413_message(monkeypatch) -> None:
    monkeypatch.setattr("backend.llm.settings", _deploy_settings())
    calls = {"count": 0}

    def _rate_limited(*_a, **_kw):
        calls["count"] += 1
        return _MockResponse(429, {"error": "limited"}, headers={"Retry-After": "0"})

    monkeypatch.setattr("backend.llm.requests.post", _rate_limited)
    monkeypatch.setattr("backend.llm.time.sleep", lambda _delay: None)
    with pytest.raises(RuntimeError, match="free AI quota is busy"):
        generate_answer([{"doc_name": "d.txt", "page": 1, "text": "Facts"}], "q?")
    assert calls["count"] == 2

    monkeypatch.setattr(
        "backend.llm.requests.post",
        lambda *_a, **_kw: _MockResponse(413, {"error": "too large"}),
    )
    with pytest.raises(RuntimeError, match="too large for the free AI quota"):
        generate_answer([{"doc_name": "d.txt", "page": 1, "text": "Facts"}], "q?")


def test_deploy_mode_never_calls_localhost(monkeypatch) -> None:
    called = False

    def _forbid_post(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("HTTP call must not be made to localhost in deploy mode")

    monkeypatch.setattr("backend.llm.requests.post", _forbid_post)

    monkeypatch.setattr(
        "backend.llm.settings",
        _deploy_settings(llm_base_url="http://localhost:11434"),
    )
    with pytest.raises(RuntimeError, match="localhost"):
        generate_answer([{"doc_name": "a.txt", "page": 1, "text": "x"}], "q?")
    assert not called

    monkeypatch.setattr(
        "backend.llm.settings",
        _deploy_settings(llm_provider="ollama"),
    )
    with pytest.raises(RuntimeError, match="not available in deploy mode"):
        generate_answer([{"doc_name": "a.txt", "page": 1, "text": "x"}], "q?")
    assert not called


def test_settings_precedence_and_no_crash_without_secrets(monkeypatch) -> None:
    monkeypatch.setattr("config.settings.load_dotenv", lambda **_kw: False)
    monkeypatch.delenv("APP_MODE", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("TOP_K", raising=False)
    monkeypatch.setattr("config.settings._load_secrets_mapping", lambda: {})

    defaults = load_settings()
    assert defaults.app_mode == "local"
    assert defaults.llm_provider == "ollama"
    assert defaults.enable_ocr is True
    assert defaults.enable_reranker is True
    assert defaults.top_k == 8

    monkeypatch.setenv("APP_MODE", "deploy")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("TOP_K", "6")
    from_env = load_settings()
    assert from_env.app_mode == "deploy"
    assert from_env.llm_provider == "hosted"
    assert from_env.llm_model == "env-model"
    assert from_env.enable_ocr is False
    assert from_env.enable_reranker is False
    assert from_env.top_k == 6

    monkeypatch.setattr(
        "config.settings._load_secrets_mapping",
        lambda: {"LLM_MODEL": "secret-model", "MAX_DOCS": "2"},
    )
    from_secrets = load_settings()
    assert from_secrets.llm_model == "secret-model"
    assert from_secrets.max_docs == 2


def test_two_sessions_are_isolated(tmp_path: Path) -> None:
    paths_a = get_session_paths("session-a", is_deploy=True, deploy_root=tmp_path)
    paths_b = get_session_paths("session-b", is_deploy=True, deploy_root=tmp_path)

    db_a = Database(paths_a.db_path)
    store_a = VectorStore(paths_a.vector_dir)
    db_b = Database(paths_b.db_path)
    store_b = VectorStore(paths_b.vector_dir)

    process_document(
        _FakeUpload("alpha.txt", b"Secret token for session A is ALPHA-999."),
        db_a,
        store_a,
        upload_dir=paths_a.uploads_dir,
    )
    process_document(
        _FakeUpload("beta.txt", b"Secret token for session B is BETA-111."),
        db_b,
        store_b,
        upload_dir=paths_b.uploads_dir,
    )

    assert [d["doc_name"] for d in db_a.list_documents()] == ["alpha.txt"]
    assert [d["doc_name"] for d in db_b.list_documents()] == ["beta.txt"]

    hits_a = retrieve("What is the secret token?", db_a, store_a, top_k=4)
    hits_b = retrieve("What is the secret token?", db_b, store_b, top_k=4)
    assert any("ALPHA-999" in h["text"] for h in hits_a)
    assert not any("BETA-111" in h["text"] for h in hits_a)
    assert any("BETA-111" in h["text"] for h in hits_b)
    assert not any("ALPHA-999" in h["text"] for h in hits_b)
    assert embed_texts(["hi"]).shape == (1, 384)


def test_old_session_folders_are_cleaned_up(tmp_path: Path) -> None:
    old_dir = tmp_path / "old-session"
    fresh_dir = tmp_path / "fresh-session"
    old_dir.mkdir()
    fresh_dir.mkdir()
    (old_dir / "doc.txt").write_text("stale", encoding="utf-8")

    now = time.time()
    old_time = now - 7300
    import os

    os.utime(old_dir, (old_time, old_time))
    os.utime(fresh_dir, (now, now))

    removed = cleanup_expired_sessions(deploy_root=tmp_path, max_age_seconds=7200, now=now)
    assert removed == [old_dir]
    assert not old_dir.exists()
    assert fresh_dir.exists()


def test_deploy_file_page_document_and_question_limits(tmp_path: Path) -> None:
    paths = get_session_paths("limits", is_deploy=True, deploy_root=tmp_path)
    db = Database(paths.db_path)
    store = VectorStore(paths.vector_dir)

    with pytest.raises(ValueError, match="1 MB limit"):
        process_document(
            _FakeUpload("big.txt", b"x" * (2 * 1024 * 1024)),
            db,
            store,
            upload_dir=paths.uploads_dir,
            max_file_mb=1,
        )

    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=72, height=72)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    with pytest.raises(ValueError, match="2 page limit"):
        process_document(
            _FakeUpload("three_pages.pdf", pdf_buf.getvalue()),
            db,
            store,
            upload_dir=paths.uploads_dir,
            max_pages=2,
        )

    process_document(
        _FakeUpload("one.txt", b"First document content."),
        db,
        store,
        upload_dir=paths.uploads_dir,
        max_docs=1,
    )
    with pytest.raises(ValueError, match="Document limit reached"):
        process_document(
            _FakeUpload("two.txt", b"Second document content."),
            db,
            store,
            upload_dir=paths.uploads_dir,
            max_docs=1,
        )


def test_deploy_question_limit_and_notices_in_app(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    deploy = _deploy_settings(max_questions=1)
    monkeypatch.setattr("config.settings.settings", deploy)
    monkeypatch.setattr("backend.llm.settings", deploy)
    monkeypatch.setattr("backend.session_storage.get_deploy_root", lambda: tmp_path)

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()

    assert any("Temporary workspace" in block.value for block in at.markdown)
    assert any("Do not upload confidential files" in block.value for block in at.markdown)
    assert any("Make sense of every document." in block.value for block in at.markdown)

    at.chat_input[0].set_value("First question?").run()
    assert not any("Question limit reached" in err.value for err in at.error)

    at.chat_input[0].set_value("Second question?").run()
    assert any("Question limit reached" in err.value for err in at.error)
