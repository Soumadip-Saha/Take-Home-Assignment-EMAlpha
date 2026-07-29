"""Content extraction via trafilatura (CPU-bound -> run off the event loop)
plus language detection. Article language is detected from the extracted
text itself, never assumed from the query's target language -- a query
biased toward Japanese sources can still legitimately surface an
English-language article, and the stored `language` field should reflect
what the article actually is.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timezone

import trafilatura
from langdetect import DetectorFactory, LangDetectException, detect

from app.db.models import ExtractionResult

# langdetect's detector uses a seeded RNG internally (random.gauss/random.choice);
# without a fixed seed, the same text can classify as a different language on
# different runs. A stored article's language field must be deterministic.
DetectorFactory.seed = 0

logger = logging.getLogger(__name__)


def _extract_sync(html: str, url: str) -> dict | None:
    raw = trafilatura.extract(
        html,
        url=url,
        output_format="json",
        with_metadata=True,
        favor_precision=True,
    )
    if not raw:
        return None
    return json.loads(raw)


async def extract_content(html: str, url: str) -> ExtractionResult | None:
    data = await asyncio.to_thread(_extract_sync, html, url)
    if not data or not data.get("text"):
        return None

    text = data["text"].strip()
    if not text:
        return None

    return ExtractionResult(
        text=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        language=_detect_language(text),
        title=data.get("title") or None,
        publisher=data.get("source-hostname") or None,
        published_at=_normalize_date(data.get("date")),
    )


def _detect_language(text: str) -> str | None:
    try:
        return detect(text)
    except LangDetectException:
        return None


def _normalize_date(date_str: str | None) -> str | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        return None
