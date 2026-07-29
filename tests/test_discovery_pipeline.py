from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from app.config.settings import DiscoveryConfig, QueryConfig
from app.discovery.pipeline import discover_query
from app.discovery.rate_limit import RateLimiter
from app.discovery.rss import build_feed_url

FIXTURE = (Path(__file__).parent / "fixtures" / "google_news_sample.xml").read_bytes()


@pytest.mark.asyncio
@respx.mock
async def test_discover_query_resolves_and_canonicalizes_all_items():
    cfg = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig(max_articles_per_query=20, recency_hours=48)
    feed_url = build_feed_url(cfg, discovery_cfg)

    respx.get(feed_url).mock(return_value=httpx.Response(200, content=FIXTURE))
    respx.get(url__regex=r"https://news\.google\.com/rss/articles/.*").mock(
        return_value=httpx.Response(301, headers={"Location": "https://www.nikkei.com/real-article/?utm_source=x"})
    )
    respx.get("https://www.nikkei.com/real-article/").mock(return_value=httpx.Response(200))

    async with httpx.AsyncClient() as client:
        results = await discover_query(client, cfg, discovery_cfg, RateLimiter(rate_per_sec=0))

    assert len(results) == 2
    assert results[0].url_canonical == "https://www.nikkei.com/real-article"
    assert results[0].url_hash == results[1].url_hash  # both items redirect to the same publisher URL here
    assert results[0].publisher == "日本経済新聞"


@pytest.mark.asyncio
@respx.mock
async def test_discover_query_skips_unresolvable_items_without_failing_the_batch():
    cfg = QueryConfig(query="q", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig(max_articles_per_query=20, recency_hours=48)
    feed_url = build_feed_url(cfg, discovery_cfg)

    respx.get(feed_url).mock(return_value=httpx.Response(200, content=FIXTURE))
    # Both article redirects fail outright (e.g. network error, no embeddable payload).
    respx.get(url__regex=r"https://news\.google\.com/rss/articles/.*").mock(
        side_effect=httpx.ConnectError("boom")
    )

    async with httpx.AsyncClient() as client:
        results = await discover_query(client, cfg, discovery_cfg, RateLimiter(rate_per_sec=0))

    assert results == []


@pytest.mark.asyncio
@respx.mock
async def test_discover_query_survives_a_truly_unexpected_exception_during_resolve():
    # Distinct from the ConnectError case above: resolve_google_news_url
    # catches httpx.HTTPError internally and returns None gracefully. This
    # covers the outer safety net for anything resolve.py itself doesn't
    # catch (e.g. a bug), which must still not abort the rest of the batch.
    cfg = QueryConfig(query="q", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig(max_articles_per_query=20, recency_hours=48)
    feed_url = build_feed_url(cfg, discovery_cfg)

    respx.get(feed_url).mock(return_value=httpx.Response(200, content=FIXTURE))
    respx.get(url__regex=r"https://news\.google\.com/rss/articles/.*").mock(side_effect=RuntimeError("boom"))

    async with httpx.AsyncClient() as client:
        results = await discover_query(client, cfg, discovery_cfg, RateLimiter(rate_per_sec=0))

    assert results == []


@pytest.mark.asyncio
@respx.mock
async def test_discover_query_respects_max_articles_per_query():
    cfg = QueryConfig(query="q", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig(max_articles_per_query=1, recency_hours=48)
    feed_url = build_feed_url(cfg, discovery_cfg)

    respx.get(feed_url).mock(return_value=httpx.Response(200, content=FIXTURE))
    respx.get(url__regex=r"https://news\.google\.com/rss/articles/.*").mock(
        return_value=httpx.Response(301, headers={"Location": "https://www.nikkei.com/real-article/"})
    )
    respx.get("https://www.nikkei.com/real-article/").mock(return_value=httpx.Response(200))

    async with httpx.AsyncClient() as client:
        results = await discover_query(client, cfg, discovery_cfg, RateLimiter(rate_per_sec=0))

    assert len(results) == 1
