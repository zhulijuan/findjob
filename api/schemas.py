from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    model: str


class Citation(BaseModel):
    rank: int
    source_file: str
    heading: str
    score: float
    chunk_id: str


class RagResponse(BaseModel):
    answer: str
    citations: list[Citation]
    model: str


class HealthResponse(BaseModel):
    status: str
