from __future__ import annotations

import httpx
import pytest
import respx

from app.config.settings import ExtractionConfig
from app.extraction.fetch import FetchError, fetch_html

FAST_CFG = ExtractionConfig(max_retries=3, backoff_base_sec=0.01, timeout_sec=5.0, min_text_chars=250)


@pytest.mark.asyncio
@respx.mock
async def test_fetch_succeeds_on_first_try():
    respx.get("https://example.com/a").mock(return_value=httpx.Response(200, text="hello"))
    async with httpx.AsyncClient() as client:
        text = await fetch_html(client, "https://example.com/a", FAST_CFG)
    assert text == "hello"


@pytest.mark.asyncio
@respx.mock
async def test_fetch_retries_transient_5xx_then_succeeds():
    route = respx.get("https://example.com/a")
    route.side_effect = [httpx.Response(503), httpx.Response(200, text="recovered")]
    async with httpx.AsyncClient() as client:
        text = await fetch_html(client, "https://example.com/a", FAST_CFG)
    assert text == "recovered"
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_fetch_does_not_retry_permanent_404():
    route = respx.get("https://example.com/gone").mock(return_value=httpx.Response(404))
    async with httpx.AsyncClient() as client:
        with pytest.raises(FetchError):
            await fetch_html(client, "https://example.com/gone", FAST_CFG)
    assert route.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_fetch_gives_up_after_max_retries_on_persistent_5xx():
    route = respx.get("https://example.com/down").mock(return_value=httpx.Response(503))
    async with httpx.AsyncClient() as client:
        with pytest.raises(FetchError):
            await fetch_html(client, "https://example.com/down", FAST_CFG)
    # max_retries=3 means 3 retries *after* the first attempt -> 4 total calls.
    assert route.call_count == FAST_CFG.max_retries + 1


@pytest.mark.asyncio
@respx.mock
async def test_fetch_retries_on_connection_error():
    route = respx.get("https://example.com/flaky")
    route.side_effect = [httpx.ConnectError("boom"), httpx.Response(200, text="ok")]
    async with httpx.AsyncClient() as client:
        text = await fetch_html(client, "https://example.com/flaky", FAST_CFG)
    assert text == "ok"
    assert route.call_count == 2
