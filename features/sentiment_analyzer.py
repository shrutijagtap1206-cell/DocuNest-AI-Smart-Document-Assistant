import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from backend.llm import ANALYSIS_MAX_OUTPUT_TOKENS, generate_text, parse_json_object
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
        'negative), reason, supporting_quotes, and per_section. Return exactly one '
        'JSON object like {"tone":"neutral","reason":"...","supporting_quotes":'
        '[{"quote":"exact source text","page":1}],"per_section":{}}. '
        "Do not use markdown or extra text. "
        "Use only supplied text.\n\n" + document[:12000]
    )
    data = parse_json_object(
        generate_text(
            prompt,
            max_output_tokens=ANALYSIS_MAX_OUTPUT_TOKENS,
            json_mode=True,
        ),
        "Sentiment analysis",
    )
    quotes = data.get("supporting_quotes", [])
    if isinstance(quotes, list):
        normalized_quotes = []
        for quote in quotes:
            if not isinstance(quote, str):
                normalized_quotes.append(quote)
                continue
            normalized_quote = re.sub(r"\s+", " ", quote).strip().casefold()
            page_number = next(
                (
                    int(page["page"])
                    for page in pages
                    if normalized_quote
                    in re.sub(r"\s+", " ", page["text"]).casefold()
                ),
                None,
            )
            if page_number is None:
                raise RuntimeError(
                    "Sentiment analysis returned a quote that could not be matched "
                    "to a source page. Please try again."
                )
            normalized_quotes.append({"quote": quote, "page": page_number})
        data["supporting_quotes"] = normalized_quotes
    try:
        return SentimentResult.model_validate(data)
    except ValidationError as exc:
        raise RuntimeError(
            "Sentiment analysis returned an invalid result. Please try again."
        ) from exc
