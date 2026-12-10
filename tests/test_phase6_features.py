import json
from pathlib import Path

from features.document_classifier import classify_document
from features.sentiment_analyzer import analyze_sentiment
from features.translator import translate_pages


def test_translate_pages_preserve_page() -> None:
    import features.translator as translator

    translator.generate_text = lambda _prompt: "अनुवाद"
    result = translate_pages([{"page": 2, "text": "Hello"}], "Marathi")
    assert result.pages[0].page == 2
    assert result.pages[0].text == "अनुवाद"
    assert result.warning


def test_sentiment_structured(monkeypatch) -> None:
    monkeypatch.setattr(
        "features.sentiment_analyzer.generate_text",
        lambda _prompt: json.dumps(
            {
                "tone": "positive",
                "reason": "Positive language",
                "supporting_quotes": [{"quote": "excellent", "page": 1}],
                "per_section": {},
            }
        ),
    )
    result = analyze_sentiment([{"page": 1, "text": "excellent"}])
    assert result.tone == "positive"
    assert result.supporting_quotes[0].page == 1


def test_classification_and_labeled_fixture(monkeypatch) -> None:
    fixture = json.loads(
        (Path(__file__).parent.parent / "evaluation/analysis_labeled.json").read_text()
    )
    labels = ["invoice", "contract", "research paper"]
    responses = iter(
        [
            json.dumps({"category": "invoice", "confidence": 0.9, "reason": "invoice"}),
            json.dumps({"category": "contract", "confidence": 0.9, "reason": "contract"}),
            json.dumps(
                {"category": "research paper", "confidence": 0.9, "reason": "research"}
            ),
        ]
    )
    monkeypatch.setattr(
        "features.document_classifier.generate_text",
        lambda _prompt: next(responses),
    )
    predictions = [
        classify_document(item["text"], labels).category
        for item in fixture["classification"]
    ]
    labels_actual = [item["label"] for item in fixture["classification"]]
    accuracy = sum(a == b for a, b in zip(predictions, labels_actual)) / len(labels_actual)
    assert accuracy == 1.0
