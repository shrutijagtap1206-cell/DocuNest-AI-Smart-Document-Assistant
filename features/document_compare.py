import difflib

from pydantic import BaseModel


class Comparison(BaseModel):
    similarities: list[str]
    differences: list[str]


def compare_documents(text_a: str, text_b: str) -> Comparison:
    """Compare two texts with line-level similarity and differences."""
    lines_a = set(text_a.splitlines())
    lines_b = set(text_b.splitlines())
    similarities = sorted(lines_a.intersection(lines_b))
    matcher = difflib.SequenceMatcher(None, text_a, text_b)
    differences = [
        op
        for op in matcher.get_opcodes()
        if op[0] != "equal"
    ]
    return Comparison(
        similarities=similarities[:20],
        differences=[f"{op}: {matcher.a[op[1]:op[2]][:120]}" for op in differences[:20]],
    )
