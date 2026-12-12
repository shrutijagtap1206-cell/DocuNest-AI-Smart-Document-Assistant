from pydantic import BaseModel, Field

from backend.llm import ANALYSIS_MAX_OUTPUT_TOKENS, generate_text
from config.settings import settings


class TranslatedPage(BaseModel):
    page: int
    text: str


class TranslationResult(BaseModel):
    language: str
    pages: list[TranslatedPage] = Field(default_factory=list)
    warning: str = "Translation quality depends on the configured local model."


def translate_pages(pages: list[dict], language: str) -> TranslationResult:
    """Translate page text chunk by chunk while preserving page references."""
    translated = []
    remaining = settings.analyze_max_chars if settings.is_deploy else None
    for page in pages:
        if remaining is not None and remaining <= 0:
            break
        page_text = page["text"]
        if remaining is not None:
            page_text = page_text[:remaining]
            remaining -= len(page_text)
        chunks = [
            page_text[offset : offset + 3000]
            for offset in range(0, max(1, len(page_text)), 3000)
        ]
        parts = []
        for chunk in chunks:
            prompt = (
                f"Translate the following text accurately into {language}. "
                "Preserve paragraph structure and return only translated text.\n\n"
                + chunk
            )
            parts.append(
                generate_text(
                    prompt,
                    max_output_tokens=ANALYSIS_MAX_OUTPUT_TOKENS,
                ).strip()
            )
        translated.append(TranslatedPage(page=int(page["page"]), text="\n".join(parts)))
    return TranslationResult(language=language, pages=translated)
