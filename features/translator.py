from pydantic import BaseModel, Field

from backend.llm import generate_text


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
    for page in pages:
        chunks = [
            page["text"][offset : offset + 3000]
            for offset in range(0, max(1, len(page["text"])), 3000)
        ]
        parts = []
        for chunk in chunks:
            prompt = (
                f"Translate the following text accurately into {language}. "
                "Preserve paragraph structure and return only translated text.\n\n"
                + chunk
            )
            parts.append(generate_text(prompt).strip())
        translated.append(TranslatedPage(page=int(page["page"]), text="\n".join(parts)))
    return TranslationResult(language=language, pages=translated)
