from pydantic import BaseModel, Field, ValidationError

from backend.llm import ANALYSIS_MAX_OUTPUT_TOKENS, generate_text, parse_json_object
from config.settings import settings


class ClassificationResult(BaseModel):
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def classify_document(text: str, labels: list[str]) -> ClassificationResult:
    """Classify a document into a user-editable label list."""
    labels = [label.strip() for label in labels if label.strip()]
    if not labels:
        raise ValueError("Provide at least one category label.")
    if settings.is_deploy:
        text = text[: settings.analyze_max_chars]
    prompt = (
        "Classify the document into exactly one category from this list: "
        f"{labels}. Return exactly one JSON object with category, confidence "
        "(0 to 1), and reason; do not include markdown or extra text.\n\n"
        + text[:12000]
    )
    try:
        result = ClassificationResult.model_validate(
            parse_json_object(
                generate_text(
                    prompt,
                    max_output_tokens=ANALYSIS_MAX_OUTPUT_TOKENS,
                    json_mode=True,
                ),
                "Document classification",
            )
        )
    except ValidationError as exc:
        raise RuntimeError(
            "The model returned an invalid classification. Please try again."
        ) from exc
    if result.category not in labels:
        raise RuntimeError(
            "The model selected a category outside the provided labels. Please try again."
        )
    return result
