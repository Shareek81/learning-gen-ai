from typing import List
from pydantic import BaseModel, Field


class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous.")

class AnswerQuestion(BaseModel):
    answer: str = Field(description="~250 word detailed answer to the user's question.")
    reflection: Reflection = Field(description="Reflection on the answer.")
    search_queries: List[str] = Field(
        description="1-3 search queries to research improvements to answer the critique of your currect answer."
    )

class ReviseAnswer(AnswerQuestion):
    references: List[str] = Field(
        description="Citations motivating your updated answer."
    )