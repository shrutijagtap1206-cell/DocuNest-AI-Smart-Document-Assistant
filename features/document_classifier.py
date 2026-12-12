from pydantic import BaseModel, Field

from backend.llm import generate_text
from config.settings import settings


class ClassificationResult(BaseModel):
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def classify_document(text: str, labels: list[str]) -> ClassificationResult:
    """Classify a document into a user-editable label list."""
    if settings.is_deploy:
        text = text[: settings.analyze_max_chars]
    prompt = (
        "Classify the document into exactly one category from this list: "
        f"{labels}. Return JSON with category, confidence (0 to 1), and reason.\n\n"
        + text[:12000]
    )
    import json

    data = json.loads(generate_text(prompt))
    category = data.get("category", "")
    if category not in labels:
        category = labels[0]
    confidence = float(data.get("confidence", 0.0))
    confidence = max(0.0, min(1.0, confidence))
    return ClassificationResult(
        category=category,
        confidence=confidence,
        reason=str(data.get("reason", "")),
    )
