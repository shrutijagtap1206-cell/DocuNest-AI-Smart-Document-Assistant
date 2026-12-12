import json
import math
import re
import time
from urllib.parse import urlparse

import requests

from config.settings import settings


NOT_FOUND = "I could not find this in the document."
CONTEXT_TOKEN_BUDGET = 3000
ANALYSIS_MAX_OUTPUT_TOKENS = 1200


def _format_http_error(response: requests.Response | None) -> str:
    if response is None:
        return ""
    detail = response.text.strip()
    return f" (HTTP {response.status_code}{f': {detail}' if detail else ''})"


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _build_context(context_chunks: list[dict]) -> str:
    remaining = CONTEXT_TOKEN_BUDGET
    parts = []
    for chunk in context_chunks:
        header = f"[File: {chunk['doc_name']} | page {chunk['page']}]\n"
        header_tokens = _estimate_tokens(header)
        if header_tokens >= remaining:
            break
        separator_tokens = _estimate_tokens("\n\n") if parts else 0
        text = _truncate_to_token_budget(
            chunk["text"],
            remaining - header_tokens - separator_tokens,
        )
        if not text:
            continue
        block = header + text
        parts.append(block)
        remaining -= _estimate_tokens(block) + separator_tokens
        if len(text) < len(chunk["text"]):
            break
    return "\n\n".join(parts)


def _estimate_tokens(text: str) -> int:
    word_and_punctuation_count = len(re.findall(r"\w+|[^\w\s]", text))
    return max(
        math.ceil(len(text) / 3),
        math.ceil(word_and_punctuation_count * 1.3),
    )


def _truncate_to_token_budget(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if _estimate_tokens(text) <= budget:
        return text

    low, high = 0, len(text)
    while low < high:
        midpoint = (low + high + 1) // 2
        if _estimate_tokens(text[:midpoint]) <= budget:
            low = midpoint
        else:
            high = midpoint - 1
    end = text.rfind(" ", 0, low)
    if end > low * 0.8:
        low = end
    return text[:low]


def _grounding_instructions() -> str:
    return (
        "Answer only from the provided document context and in the same language as "
        "the question. Each excerpt is labeled [File: name | page N]. If sources "
        "conflict, prefer the most recent source by effective date, version number, "
        "or meeting date (not upload time), and state the older value as well when "
        "relevant. If the context does not contain the answer, say exactly: "
        f'"{NOT_FOUND}"'
    )


def parse_json_object(response_text: str, feature_name: str) -> dict:
    """Extract a JSON object from model output, including fenced or prefaced output."""
    decoder = json.JSONDecoder()
    for offset, character in enumerate(response_text):
        if character == "{":
            try:
                value, _ = decoder.raw_decode(response_text[offset:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise RuntimeError(f"{feature_name} returned invalid JSON. Please try again.")


def _call_ollama(prompt: str, json_mode: bool = False) -> str:
    """Send a prompt to local Ollama and raise RuntimeError with real error details."""
    base_url = (settings.ollama_base_url or "http://localhost:11434").rstrip("/")
    model = settings.ollama_model
    if settings.is_deploy:
        raise RuntimeError("Ollama localhost calls are disabled in deploy mode.")
    url = f"{base_url}/api/generate"
    request_body = {"model": model, "prompt": prompt, "stream": False}
    if json_mode:
        request_body["format"] = "json"
    try:
        response = requests.post(
            url,
            json=request_body,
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


def _call_hosted(
    messages: list[dict[str, str]],
    max_output_tokens: int | None = None,
    json_mode: bool = False,
) -> str:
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
        "max_tokens": max_output_tokens or settings.llm_max_output_tokens,
    }
    if settings.llm_reasoning_effort:
        body["reasoning_effort"] = settings.llm_reasoning_effort
    if json_mode:
        body["response_format"] = {"type": "json_object"}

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
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Hosted LLM returned an unexpected response format.") from exc

    text = (content or "").strip()
    if not text:
        if finish_reason == "length":
            raise RuntimeError(
                "Hosted LLM stopped before producing an answer because its output "
                "limit was reached. Lower reasoning effort or increase "
                "LLM_MAX_OUTPUT_TOKENS."
            )
        raise RuntimeError(
            "Hosted LLM returned an empty response"
            + (f" (finish reason: {finish_reason})." if finish_reason else ".")
        )
    return text


def _active_provider() -> str:
    if settings.is_deploy and settings.llm_provider == "ollama":
        raise RuntimeError(
            "Ollama provider is not available in deploy mode. Set LLM_PROVIDER=hosted."
        )
    return settings.llm_provider


def generate_text(
    prompt: str,
    max_output_tokens: int | None = None,
    json_mode: bool = False,
) -> str:
    """Call configured LLM provider with a raw prompt."""
    provider = _active_provider()
    if provider == "hosted":
        return _call_hosted(
            [{"role": "user", "content": prompt}],
            max_output_tokens=max_output_tokens,
            json_mode=json_mode,
        )
    if provider == "ollama":
        return _call_ollama(prompt, json_mode=json_mode)
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")


def generate_answer(context_chunks: list[dict], question: str) -> str:
    """Generate a grounded answer through the configured LLM provider."""
    context = _build_context(context_chunks)
    provider = _active_provider()
    if provider == "hosted":
        messages = [
            {
                "role": "system",
                "content": _grounding_instructions(),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        return _call_hosted(messages)
    if provider == "ollama":
        prompt = (
            f"{_grounding_instructions()}\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        return _call_ollama(prompt)
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")
