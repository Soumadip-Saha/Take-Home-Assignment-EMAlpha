"""Extraction orchestration: fetch (retry-then-drop) -> trafilatura extract
-> min-length quality gate. Returns an outcome the worker maps to a DB status
and an audit event -- it never raises for expected failure modes, since one
article failing must never abort the run.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import httpx

from app.config.settings import ExtractionConfig
from app.db.models import ExtractionResult
from app.extraction.extract import extract_content
from app.extraction.fetch import FetchError, fetch_html


class ExtractionOutcome(StrEnum):
    OK = "ok"
    FETCH_FAILED = "fetch_failed"
    NO_CONTENT = "no_content"
    TOO_SHORT = "too_short"


@dataclass(slots=True)
class ExtractionAttempt:
    outcome: ExtractionOutcome
    result: ExtractionResult | None = None
    error: str | None = None


async def extract_article(client: httpx.AsyncClient, url: str, cfg: ExtractionConfig) -> ExtractionAttempt:
    try:
        html = await fetch_html(client, url, cfg)
    except FetchError as exc:
        return ExtractionAttempt(outcome=ExtractionOutcome.FETCH_FAILED, error=str(exc))

    result = await extract_content(html, url)
    if result is None:
        return ExtractionAttempt(outcome=ExtractionOutcome.NO_CONTENT)

    if len(result.text) < cfg.min_text_chars:
        return ExtractionAttempt(outcome=ExtractionOutcome.TOO_SHORT, result=result)

    return ExtractionAttempt(outcome=ExtractionOutcome.OK, result=result)
