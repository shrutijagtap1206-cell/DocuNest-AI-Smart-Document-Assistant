import json

from features.information_extractor import extract_information
from features.quiz_generator import generate_quiz
from features.summarizer import summarize_document


def test_summarizer(monkeypatch) -> None:
    monkeypatch.setattr(
        "features.summarizer.generate_text",
        lambda _prompt: json.dumps({"summary": "Short", "key_points": ["Point"]}),
    )
    result = summarize_document("A document")
    assert result.summary == "Short"
    assert result.key_points == ["Point"]


def test_extractor(monkeypatch) -> None:
    monkeypatch.setattr(
        "features.information_extractor.generate_text",
        lambda _prompt: json.dumps({"name": "Ada"}),
    )
    result = extract_information("Ada is here", ["name"])
    assert result.fields["name"] == "Ada"


def test_quiz(monkeypatch) -> None:
    monkeypatch.setattr(
        "features.quiz_generator.generate_text",
        lambda _prompt: json.dumps(
            {"questions": [{"question": "Who?", "answer": "Ada"}]}
        ),
    )
    result = generate_quiz("Ada")
    assert result.questions[0].answer == "Ada"
