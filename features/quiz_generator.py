from pydantic import BaseModel

from backend.llm import generate_text


class QuizQuestion(BaseModel):
    question: str
    answer: str


class Quiz(BaseModel):
    questions: list[QuizQuestion]


def generate_quiz(text: str, count: int = 5) -> Quiz:
    """Generate a structured quiz from document text."""
    prompt = (
        f"Create {count} question-and-answer pairs in JSON with key "
        '"questions", each item containing "question" and "answer". '
        "Use only the document.\n\n" + text[:12000]
    )
    import json

    data = json.loads(generate_text(prompt))
    return Quiz.model_validate(data)
