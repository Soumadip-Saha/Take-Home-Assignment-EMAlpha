"""Lightweight records passed between pipeline stages and the repository.

Not pydantic: these never cross a process boundary (no wire serialization,
no user input to validate) so a plain dataclass is enough.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ExtractionStatus(StrEnum):
    PENDING = "pending"
    OK = "ok"
    FAILED = "failed"
    DROPPED = "dropped"
    DUPLICATE = "duplicate"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SentimentLabel(StrEnum):
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"


class EventLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(slots=True)
class ArticleStub:
    """Claims a (query_id, url_hash) slot before fetch/extraction runs."""

    run_id: int
    query_id: int
    url_canonical: str
    url_hash: str
    title: str | None = None
    publisher: str | None = None
    published_at: str | None = None


@dataclass(slots=True)
class ExtractionResult:
    text: str
    content_hash: str
    language: str | None
    title: str | None = None
    publisher: str | None = None
    published_at: str | None = None


@dataclass(slots=True)
class ScoreResult:
    relevance_cosine: float
    relevance_llm: float
    relevance_final: float
    sentiment_llm: float
    sentiment_final: float
    label: SentimentLabel
    model_chat: str
    model_embedding: str
