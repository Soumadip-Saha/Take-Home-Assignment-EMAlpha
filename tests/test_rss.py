from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from app.config.settings import DiscoveryConfig, QueryConfig
from app.discovery.rate_limit import RateLimiter
from app.discovery.rss import build_feed_url, fetch_feed, parse_feed

FIXTURE = (Path(__file__).parent / "fixtures" / "google_news_sample.xml").read_bytes()


def test_build_feed_url_includes_language_country_and_recency():
    cfg = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig(recency_hours=48)
    url = build_feed_url(cfg, discovery_cfg)

    assert url.startswith("https://news.google.com/rss/search?")
    assert "hl=ja-JP" in url
    assert "gl=JP" in url
    assert "ceid=JP%3Aja" in url
    assert "when%3A48h" in url


def test_parse_feed_extracts_title_publisher_and_published_at():
    items = parse_feed(FIXTURE)
    assert len(items) == 2

    first = items[0]
    assert "日本銀行" in first.title
    assert first.publisher == "日本経済新聞"
    assert first.published_at == "2026-07-15T09:10:00+00:00"
    assert first.google_url.startswith("https://news.google.com/rss/articles/")


def test_parse_feed_handles_missing_source_gracefully():
    items = parse_feed(FIXTURE)
    second = items[1]
    assert second.publisher is None


def test_parse_feed_handles_missing_pubdate_gracefully():
    xml_without_pubdate = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
    <item>
    <title>no date here</title>
    <link>https://news.google.com/rss/articles/CBMiNoDate?oc=5</link>
    </item>
    </channel></rss>
    """
    items = parse_feed(xml_without_pubdate)
    assert len(items) == 1
    assert items[0].published_at is None


@pytest.mark.asyncio
@respx.mock
async def test_fetch_feed_requests_built_url_and_parses_response():
    cfg = QueryConfig(query="q", country="JP", language="ja")
    discovery_cfg = DiscoveryConfig()
    url = build_feed_url(cfg, discovery_cfg)

    respx.get(url).mock(return_value=httpx.Response(200, content=FIXTURE))

    async with httpx.AsyncClient() as client:
        items = await fetch_feed(client, cfg, discovery_cfg, RateLimiter(rate_per_sec=0))

    assert len(items) == 2
