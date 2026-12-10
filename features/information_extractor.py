from pydantic import BaseModel, Field

from backend.llm import generate_text


class ExtractedInformation(BaseModel):
    fields: dict[str, str] = Field(default_factory=dict)


def extract_information(text: str, fields: list[str]) -> ExtractedInformation:
    """Extract requested fields into structured pydantic output."""
    prompt = (
        "Extract these fields into JSON object keys exactly as listed: "
        f"{fields}\nDocument:\n{text[:12000]}"
    )
    import json

    data = json.loads(generate_text(prompt))
    if isinstance(data, dict) and "fields" in data:
        data = data["fields"]
    return ExtractedInformation(fields={key: str(data.get(key, "")) for key in fields})
