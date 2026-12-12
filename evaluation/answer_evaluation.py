import re


def answer_correctness(answer: str, expected_facts: list[list[str]]) -> float:
    """Score the share of required answer facts found in a generated answer."""
    if not expected_facts:
        return 0.0

    answer_numbers = {
        number.replace(",", "").rstrip("%")
        for number in re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?%?", answer)
    }
    answer_words = set(re.findall(r"[a-z]+", answer.lower()))
    matched = 0
    for alternatives in expected_facts:
        if any(
            _fact_matches(answer_numbers, answer_words, alternative)
            for alternative in alternatives
        ):
            matched += 1
    return matched / len(expected_facts)


def _fact_matches(
    answer_numbers: set[str],
    answer_words: set[str],
    fact: str,
) -> bool:
    fact_numbers = {
        number.replace(",", "").rstrip("%")
        for number in re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?%?", fact)
    }
    fact_words = set(re.findall(r"[a-z]+", fact.lower()))
    return (
        (not fact_numbers or fact_numbers.issubset(answer_numbers))
        and (not fact_words or fact_words.issubset(answer_words))
        and bool(fact_numbers or fact_words)
    )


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
