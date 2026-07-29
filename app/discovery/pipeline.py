"""Discovery orchestration: RSS fetch -> redirect resolution -> canonicalize.

Stops at a list of candidate articles; exact-dedup (DB unique constraint),
extraction, and everything downstream happen in later stages. A failure
resolving one article's redirect is logged and skipped -- it must never
abort the rest of the query's batch.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from app.config.settings import DiscoveryConfig, QueryConfig
from app.discovery.canonicalize import canonicalize_url, hash_url
from app.discovery.rate_limit import RateLimiter
from app.discovery.resolve import resolve_google_news_url
from app.discovery.rss import fetch_feed

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DiscoveredArticle:
    title: str
    url_canonical: str
    url_hash: str
    publisher: str | None
    published_at: str | None


async def discover_query(
    client: httpx.AsyncClient,
    cfg: QueryConfig,
    discovery_cfg: DiscoveryConfig,
    limiter: RateLimiter,
) -> list[DiscoveredArticle]:
    feed_items = await fetch_feed(client, cfg, discovery_cfg, limiter)
    feed_items = feed_items[: discovery_cfg.max_articles_per_query]

    results: list[DiscoveredArticle] = []
    for item in feed_items:
        try:
            resolved = await resolve_google_news_url(client, item.google_url, limiter)
        except Exception:
            logger.warning(
                "unexpected error resolving google news redirect",
                extra={"query": cfg.query, "google_url": item.google_url},
                exc_info=True,
            )
            continue

        if resolved is None:
            logger.warning(
                "could not resolve google news redirect", extra={"query": cfg.query, "google_url": item.google_url}
            )
            continue

        canonical = canonicalize_url(resolved)
        results.append(
            DiscoveredArticle(
                title=item.title,
                url_canonical=canonical,
                url_hash=hash_url(canonical),
                publisher=item.publisher,
                published_at=item.published_at,
            )
        )
    return results
