from typing import Literal

from pydantic import BaseModel, Field

from backend.llm import generate_text
from config.settings import settings


class SentimentQuote(BaseModel):
    quote: str
    page: int


class SentimentResult(BaseModel):
    tone: Literal["positive", "neutral", "negative"]
    reason: str
    supporting_quotes: list[SentimentQuote] = Field(default_factory=list)
    per_section: dict[str, str] = Field(default_factory=dict)


def analyze_sentiment(pages: list[dict]) -> SentimentResult:
    """Analyze overall document tone with page-cited supporting quotes."""
    document = "\n".join(f"[Page {page['page']}]\n{page['text'][:3000]}" for page in pages)
    if settings.is_deploy:
        document = document[: settings.analyze_max_chars]
    prompt = (
        "Analyze the document tone. Return JSON with tone (positive, neutral, "
        "negative), reason, supporting_quotes (quote and page), and per_section. "
        "Use only supplied text.\n\n" + document[:12000]
    )
    import json

    data = json.loads(generate_text(prompt))
    return SentimentResult.model_validate(data)
