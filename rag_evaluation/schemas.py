from pydantic import BaseModel, Field


class StatementList(BaseModel):
    statements: list[str] = Field(default_factory=list)


class Verdict(BaseModel):
    statement: str
    verdict: bool
    reason: str = ""


class VerdictList(BaseModel):
    verdicts: list[Verdict] = Field(default_factory=list)


class QuestionList(BaseModel):
    questions: list[str] = Field(default_factory=list)


class SentenceList(BaseModel):
    sentences: list[str] = Field(default_factory=list)
