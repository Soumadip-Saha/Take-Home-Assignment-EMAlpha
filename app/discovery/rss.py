"""Google News RSS discovery: build the per-query search feed URL, fetch it,
and parse entries into raw items (still pointing at Google redirect links --
resolution happens in resolve.py).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timezone

import feedparser
import httpx

from app.config.settings import DiscoveryConfig, QueryConfig
from app.discovery.rate_limit import RateLimiter
from app.discovery.resolve import BROWSER_HEADERS

_FEED_BASE_URL = "https://news.google.com/rss/search"


@dataclass(slots=True)
class FeedItem:
    title: str
    google_url: str
    publisher: str | None
    published_at: str | None  # ISO-8601 UTC, or None if the feed omitted it
    summary: str | None


def build_feed_url(cfg: QueryConfig, discovery_cfg: DiscoveryConfig) -> str:
    q = f"{cfg.query} when:{discovery_cfg.recency_hours}h"
    params = {
        "q": q,
        "hl": f"{cfg.language}-{cfg.country}",
        "gl": cfg.country,
        "ceid": f"{cfg.country}:{cfg.language}",
    }
    return str(httpx.URL(_FEED_BASE_URL, params=params))


async def fetch_feed(
    client: httpx.AsyncClient,
    cfg: QueryConfig,
    discovery_cfg: DiscoveryConfig,
    limiter: RateLimiter,
    timeout: float = 15.0,
) -> list[FeedItem]:
    url = build_feed_url(cfg, discovery_cfg)
    await limiter.acquire()
    resp = await client.get(url, headers=BROWSER_HEADERS, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return parse_feed(resp.content)


def parse_feed(raw_xml: bytes) -> list[FeedItem]:
    parsed = feedparser.parse(raw_xml)
    return [
        FeedItem(
            title=(entry.get("title") or "").strip(),
            google_url=entry.get("link", ""),
            publisher=_extract_publisher(entry),
            published_at=_parse_published(entry),
            summary=entry.get("summary"),
        )
        for entry in parsed.entries
        if entry.get("link")
    ]


def _extract_publisher(entry) -> str | None:
    source = entry.get("source")
    if source:
        return source.get("title")
    return None


def _parse_published(entry) -> str | None:
    struct = entry.get("published_parsed")
    if not struct:
        return None
    ts = calendar.timegm(struct)  # feedparser normalizes *_parsed to UTC
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
