import requests

from config.settings import settings


NOT_FOUND = "I could not find this in the document."


def _format_http_error(response: requests.Response | None) -> str:
    if response is None:
        return ""
    detail = response.text.strip()
    return f" (HTTP {response.status_code}{f': {detail}' if detail else ''})"


def _call_ollama(prompt: str) -> str:
    """Send a prompt to local Ollama and raise RuntimeError with real error details."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/generate"
    try:
        response = requests.post(
            url,
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Ollama request failed for model '{settings.ollama_model}' at {url}"
            f"{_format_http_error(exc.response)}: {exc}"
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {url} for model '{settings.ollama_model}': {exc}"
        ) from exc
    except ValueError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON from {url}: {exc}") from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(
            f"Ollama error for model '{settings.ollama_model}': {payload['error']}"
        )
    text = payload.get("response", "").strip() if isinstance(payload, dict) else ""
    if not text:
        raise RuntimeError(
            f"Ollama returned an empty response for model '{settings.ollama_model}'."
        )
    return text


def generate_text(prompt: str) -> str:
    """Call local Ollama with a raw prompt."""
    return _call_ollama(prompt)


def generate_answer(context_chunks: list[dict], question: str) -> str:
    """Generate a grounded answer through local Ollama."""
    context = "\n\n".join(
        f"[{chunk['doc_name']} - page {chunk['page']}]\n{chunk['text']}"
        for chunk in context_chunks
    )
    prompt = (
        "Answer only from the context below. "
        "Answer in the same language as the question. "
        "If the answer is not in the context, say exactly: "
        f'"{NOT_FOUND}"\n\n'
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return _call_ollama(prompt)
