import re


def token_overlap(answer: str, context: str) -> float:
    def tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))
    answer_tokens = tokens(answer)
    if not answer_tokens:
        return 0.0
    return len(answer_tokens.intersection(tokens(context))) / len(answer_tokens)


def faithfulness(answer: str, context: str) -> float:
    return token_overlap(answer, context)


def answer_relevancy(answer: str, reference_answer: str) -> float:
    return token_overlap(answer, reference_answer)


def unsupported_answer_rate(answers: list[str], contexts: list[str]) -> float:
    if not answers:
        return 0.0
    unsupported = sum(faithfulness(answer, context) < 0.1 for answer, context in zip(answers, contexts, strict=True))
    return unsupported / len(answers)


def citation_correctness(sources: list[dict], expected_doc: str, expected_page: int | None) -> float:
    if not sources:
        return 1.0 if expected_page is None else 0.0
    return float(
        any(
            source["doc_name"] == expected_doc and source["page"] == expected_page
            for source in sources
        )
    )
