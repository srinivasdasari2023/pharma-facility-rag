"""Data types shared across the pipeline."""

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field


class DocumentMeta(BaseModel):
    doc_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]+$")
    title: str
    revision: int = Field(ge=1)
    status: Literal["effective", "superseded"]
    effective_date: dt.date
    department: str
    access: str


class Chunk(BaseModel):
    """One section of one revision of a document."""

    section: str
    page: int | None = None
    text: str


class RetrievedChunk(Chunk):
    chunk_id: int
    doc_id: str
    title: str
    revision: int
    status: str
    score: float

    @property
    def section_number(self) -> str:
        return self.section.split(".", 1)[0].strip()

    @property
    def reference(self) -> str:
        return f"{self.doc_id} rev {self.revision}, section {self.section}"


class Citation(BaseModel):
    number: int
    doc_id: str
    title: str
    revision: int | None
    section: str
    page: int | None = None
    text: str


Outcome = Literal["answered", "not_found"]


class Answer(BaseModel):
    outcome: Outcome
    text: str
    citations: list[Citation] = []
    method: Literal["llm", "extractive", "records", "none"]
    # Why the system declined to answer, or why it did not use the LLM's draft.
    notes: list[str] = []
    resolved_question: str
