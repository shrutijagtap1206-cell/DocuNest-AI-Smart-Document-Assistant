from urllib.parse import urlparse

import requests
import time

from config.settings import settings


NOT_FOUND = "I could not find this in the document."


def _format_http_error(response: requests.Response | None) -> str:
    if response is None:
        return ""
    detail = response.text.strip()
    return f" (HTTP {response.status_code}{f': {detail}' if detail else ''})"


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _build_context(context_chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{chunk['doc_name']} - page {chunk['page']}]\n{chunk['text']}"
        for chunk in context_chunks
    )


def _call_ollama(prompt: str) -> str:
    """Send a prompt to local Ollama and raise RuntimeError with real error details."""
    base_url = (settings.ollama_base_url or "http://localhost:11434").rstrip("/")
    model = settings.ollama_model
    if settings.is_deploy:
        raise RuntimeError("Ollama localhost calls are disabled in deploy mode.")
    url = f"{base_url}/api/generate"
    try:
        response = requests.post(
            url,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=settings.llm_timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Ollama request timed out after {settings.llm_timeout}s for model '{model}'."
        ) from exc
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Ollama request failed for model '{model}' at {url}"
            f"{_format_http_error(exc.response)}: {exc}"
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {url} for model '{model}': {exc}"
        ) from exc
    except ValueError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON from {url}: {exc}") from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"Ollama error for model '{model}': {payload['error']}")
    text = payload.get("response", "").strip() if isinstance(payload, dict) else ""
    if not text:
        raise RuntimeError(f"Ollama returned an empty response for model '{model}'.")
    return text


def _call_hosted(messages: list[dict[str, str]]) -> str:
    """Send chat completion messages to an OpenAI-compatible hosted LLM endpoint."""
    base_url = settings.llm_base_url.strip().rstrip("/")
    model = settings.llm_model.strip()
    api_key = settings.llm_api_key.strip()

    if not api_key:
        raise RuntimeError(
            "Missing LLM_API_KEY. Configure LLM_API_KEY in Streamlit secrets or environment."
        )
    if not base_url:
        raise RuntimeError(
            "Missing LLM_BASE_URL. Configure an OpenAI-compatible endpoint URL."
        )
    if settings.is_deploy and _is_localhost_url(base_url):
        raise RuntimeError(
            "Deploy mode cannot use a localhost LLM_BASE_URL. Configure a hosted HTTPS endpoint."
        )
    if not model:
        raise RuntimeError("Missing LLM_MODEL. Configure a hosted model ID.")

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": settings.llm_max_output_tokens,
    }
    if settings.llm_reasoning_effort:
        body["reasoning_effort"] = settings.llm_reasoning_effort

    def _post() -> requests.Response:
        return requests.post(
            url,
            headers=headers,
            json=body,
            timeout=settings.llm_timeout,
        )

    try:
        response = _post()
        if response.status_code == 401:
            raise RuntimeError(
                "Hosted LLM authentication failed (401 Unauthorized). Check LLM_API_KEY."
            )
        if response.status_code == 429:
            retry_after = getattr(response, "headers", {}).get("Retry-After", "0")
            try:
                delay = min(max(float(retry_after), 0), 5)
            except (TypeError, ValueError):
                delay = 0
            if delay:
                time.sleep(delay)
            response = _post()
            if response.status_code == 429:
                raise RuntimeError(
                    "The free AI quota is busy or used up. Try again in a minute."
                )
        if response.status_code == 413:
            raise RuntimeError(
                "This request is too large for the free AI quota. "
                "Try a shorter question or a smaller document."
            )
        if response.status_code >= 500:
            raise RuntimeError(
                f"Hosted LLM provider error (HTTP {response.status_code}). Please try again later."
            )
        response.raise_for_status()
        payload = response.json()
    except RuntimeError:
        raise
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Hosted LLM request timed out after {settings.llm_timeout}s."
        ) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise RuntimeError(f"Hosted LLM request failed (HTTP {status}).") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach hosted LLM provider: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Hosted LLM returned invalid JSON.") from exc

    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise RuntimeError(f"Hosted LLM error: {err_msg}")

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Hosted LLM returned an unexpected response format.") from exc

    text = (content or "").strip()
    if not text:
        raise RuntimeError("Hosted LLM returned an empty response.")
    return text


def _active_provider() -> str:
    if settings.is_deploy and settings.llm_provider == "ollama":
        raise RuntimeError(
            "Ollama provider is not available in deploy mode. Set LLM_PROVIDER=hosted."
        )
    return settings.llm_provider


def generate_text(prompt: str) -> str:
    """Call configured LLM provider with a raw prompt."""
    provider = _active_provider()
    if provider == "hosted":
        return _call_hosted([{"role": "user", "content": prompt}])
    if provider == "ollama":
        return _call_ollama(prompt)
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")


def generate_answer(context_chunks: list[dict], question: str) -> str:
    """Generate a grounded answer through the configured LLM provider."""
    context = _build_context(context_chunks)
    provider = _active_provider()
    if provider == "hosted":
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer only from the context provided by the user. "
                    "Answer in the same language as the question. "
                    "If the answer is not in the context, say exactly: "
                    f'"{NOT_FOUND}"'
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        return _call_hosted(messages)
    if provider == "ollama":
        prompt = (
            "Answer only from the context below. "
            "Answer in the same language as the question. "
            "If the answer is not in the context, say exactly: "
            f'"{NOT_FOUND}"\n\n'
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        return _call_ollama(prompt)
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")
