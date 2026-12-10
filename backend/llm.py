import requests

from config.settings import settings


NOT_FOUND = "I could not find this in the document."


def generate_text(prompt: str) -> str:
    """Call local Ollama with a raw prompt."""
    try:
        response = requests.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not reach Ollama. Start Ollama and ensure the configured model is installed."
        ) from exc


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
    try:
        response = requests.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip() or NOT_FOUND
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not reach Ollama. Start Ollama and ensure the configured model is installed."
        ) from exc
