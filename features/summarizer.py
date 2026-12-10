from pydantic import BaseModel, Field

from backend.llm import generate_text


class Summary(BaseModel):
    summary: str
    key_points: list[str] = Field(default_factory=list)


def summarize_document(text: str) -> Summary:
    """Summarize document text and extract key points."""
    prompt = (
        "Summarize the document and return key points as JSON with keys "
        '"summary" and "key_points". Use only the supplied text.\n\n' + text[:12000]
    )
    import json

    data = json.loads(generate_text(prompt))
    return Summary.model_validate(data)
