"""API response models. ArticleResultOut's `article`/`relevance`/`sentiment`
shape matches the assignment's example output exactly; relevance.cosine/.llm
and sentiment.llm are additive fields exposing the ensemble sub-scores
(plan.md §4: persisted so the blend is auditable and re-tunable)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class QueryOut(BaseModel):
    id: int
    query: str
    country: str
    language: str
    enabled: bool


class ArticleOut(BaseModel):
    title: str | None
    publisher: str | None
    url: str
    published_at: str | None
    language: str | None


class RelevanceOut(BaseModel):
    score: float
    cosine: float | None = None
    llm: float | None = None


class SentimentOut(BaseModel):
    label: str
    score: float
    llm: float | None = None


class ArticleResultOut(BaseModel):
    query: str
    article: ArticleOut
    relevance: RelevanceOut
    sentiment: SentimentOut


class RunOut(BaseModel):
    id: int
    started_at: str
    finished_at: str | None
    status: str
    queries_total: int
    articles_discovered: int
    articles_stored: int
    articles_dropped: int
    articles_duplicate: int
    error_message: str | None


class EventOut(BaseModel):
    id: int
    run_id: int | None
    query_id: int | None
    article_id: int | None
    stage: str
    level: str
    message: str
    payload: dict[str, Any] | None
    ts: str
