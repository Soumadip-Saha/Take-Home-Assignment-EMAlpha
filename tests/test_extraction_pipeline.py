from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from app.config.settings import ExtractionConfig
from app.extraction.pipeline import ExtractionOutcome, extract_article

FIXTURES = Path(__file__).parent / "fixtures"
FAST_CFG = ExtractionConfig(max_retries=2, backoff_base_sec=0.01, timeout_sec=5.0, min_text_chars=250)


@pytest.mark.asyncio
@respx.mock
async def test_extract_article_ok_end_to_end():
    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")
    respx.get("https://www.nikkei.com/a").mock(return_value=httpx.Response(200, text=html))

    async with httpx.AsyncClient() as client:
        attempt = await extract_article(client, "https://www.nikkei.com/a", FAST_CFG)

    assert attempt.outcome == ExtractionOutcome.OK
    assert attempt.result is not None
    assert attempt.result.language == "ja"


@pytest.mark.asyncio
@respx.mock
async def test_extract_article_fetch_failed_after_retries():
    respx.get("https://example.com/down").mock(return_value=httpx.Response(500))

    async with httpx.AsyncClient() as client:
        attempt = await extract_article(client, "https://example.com/down", FAST_CFG)

    assert attempt.outcome == ExtractionOutcome.FETCH_FAILED
    assert attempt.result is None
    assert attempt.error is not None


@pytest.mark.asyncio
@respx.mock
async def test_extract_article_no_content_for_empty_page():
    respx.get("https://example.com/empty").mock(
        return_value=httpx.Response(200, text="<html><head><title>T</title></head><body></body></html>")
    )

    async with httpx.AsyncClient() as client:
        attempt = await extract_article(client, "https://example.com/empty", FAST_CFG)

    assert attempt.outcome == ExtractionOutcome.NO_CONTENT


@pytest.mark.asyncio
@respx.mock
async def test_extract_article_too_short_for_nav_only_boilerplate():
    respx.get("https://example.com/nav-only").mock(
        return_value=httpx.Response(200, text="<html><body><nav>menu only</nav></body></html>")
    )

    async with httpx.AsyncClient() as client:
        attempt = await extract_article(client, "https://example.com/nav-only", FAST_CFG)

    # trafilatura still extracts *something* from a nav-only page rather than
    # returning None; the min_text_chars quality gate is what actually
    # rejects this kind of thin/boilerplate content.
    assert attempt.outcome == ExtractionOutcome.TOO_SHORT


@pytest.mark.asyncio
@respx.mock
async def test_extract_article_too_short_below_min_chars():
    html = """
    <html><head><title>T</title></head>
    <body><article><h1>T</h1><p>短い記事です。これだけ。</p></article></body></html>
    """
    respx.get("https://example.com/stub").mock(return_value=httpx.Response(200, text=html))

    cfg = ExtractionConfig(max_retries=2, backoff_base_sec=0.01, timeout_sec=5.0, min_text_chars=250)
    async with httpx.AsyncClient() as client:
        attempt = await extract_article(client, "https://example.com/stub", cfg)

    assert attempt.outcome == ExtractionOutcome.TOO_SHORT
    assert attempt.result is not None  # text is kept for inspection/logging even though it's dropped
