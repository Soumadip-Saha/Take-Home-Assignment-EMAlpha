from __future__ import annotations

import base64
import json

import httpx
import pytest
import respx

from app.discovery.rate_limit import RateLimiter
from app.discovery.resolve import decode_embedded_url, resolve_google_news_url


def _fast_limiter() -> RateLimiter:
    return RateLimiter(rate_per_sec=0)  # no throttling in tests


def json_dumps_rpc_frame(decoded_url: str) -> str:
    """Mimics the shape of a real Google batchexecute response frame closely
    enough for resolve.py's parser: frames[0][2] is itself a JSON string
    whose index [1] is the decoded URL."""
    inner = json.dumps(["garturlres", decoded_url, 1])
    frames = [["wrb.fr", "Fbv4je", inner, None, None, None, "generic"]]
    return json.dumps(frames)


def _make_encoded_google_url(embedded_url: str) -> str:
    payload = b"\x08\x01\x12\x30" + embedded_url.encode() + b"\x1a\x02ja"
    segment = base64.urlsafe_b64encode(payload).rstrip(b"=").decode()
    return f"https://news.google.com/rss/articles/{segment}?oc=5"


def test_decode_embedded_url_extracts_https_url():
    target = "https://www.nikkei.com/article/DGXZQOUB123456/"
    google_url = _make_encoded_google_url(target)
    assert decode_embedded_url(google_url) == target


def test_decode_embedded_url_returns_none_for_garbage():
    assert decode_embedded_url("https://news.google.com/rss/articles/not-valid-base64!!!") is None


@pytest.mark.asyncio
@respx.mock
async def test_resolve_follows_real_redirect_to_publisher():
    google_url = "https://news.google.com/rss/articles/CBMi_redirects?oc=5"
    publisher_url = "https://www.nikkei.com/article/real-story/"

    respx.get(google_url).mock(
        return_value=httpx.Response(301, headers={"Location": publisher_url})
    )
    respx.get(publisher_url).mock(return_value=httpx.Response(200, text="ok"))

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved == publisher_url


@pytest.mark.asyncio
@respx.mock
async def test_resolve_falls_back_to_decode_when_no_redirect_happens():
    target = "https://www.reuters.com/markets/story-id"
    google_url = _make_encoded_google_url(target)

    respx.get(google_url).mock(return_value=httpx.Response(200, text="<html>interstitial</html>"))

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved == target


@pytest.mark.asyncio
@respx.mock
async def test_resolve_decodes_via_batchexecute_when_google_serves_js_shell():
    google_url = "https://news.google.com/rss/articles/CBMi_shell_page?oc=5"
    target = "https://newsdig.tbs.co.jp/articles/-/2830299"

    shell_html = (
        '<c-wiz><div jscontroller="aLI87" data-n-a-id="CBMi_shell_page" '
        'data-n-a-ts="1785302775" data-n-a-sg="AZta1JYKaZORIcXwuf8c1Q1cOZWG"></div></c-wiz>'
    )
    respx.get(google_url).mock(return_value=httpx.Response(200, text=shell_html))

    batch_response_body = (
        ")]}'\n\n"
        + json_dumps_rpc_frame(target)
    )
    respx.post("https://news.google.com/_/DotsSplashUi/data/batchexecute").mock(
        return_value=httpx.Response(200, text=batch_response_body)
    )

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved == target


@pytest.mark.asyncio
@respx.mock
async def test_resolve_returns_none_when_network_fails_and_no_embedded_url():
    google_url = "https://news.google.com/rss/articles/not-decodable-and-unreachable"
    respx.get(google_url).mock(side_effect=httpx.ConnectError("boom"))

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved is None


@pytest.mark.asyncio
@respx.mock
async def test_resolve_logs_non_2xx_response_still_hosted_on_google(caplog):
    # e.g. the article was removed -- distinct from a network-level failure
    # or a rate-limit/bot-block, which is why it's logged separately.
    google_url = "https://news.google.com/rss/articles/CBMi_error_page?oc=5"
    respx.get(google_url).mock(return_value=httpx.Response(404, text="<html>not found</html>"))

    with caplog.at_level("WARNING"):
        async with httpx.AsyncClient() as client:
            resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved is None
    assert any("non-2xx response" in r.message for r in caplog.records)


@pytest.mark.asyncio
@respx.mock
async def test_resolve_returns_none_when_batchexecute_post_fails():
    google_url = "https://news.google.com/rss/articles/CBMi_shell_post_fail?oc=5"
    shell_html = (
        '<c-wiz><div jscontroller="aLI87" data-n-a-ts="123" data-n-a-sg="sig"></div></c-wiz>'
    )
    respx.get(google_url).mock(return_value=httpx.Response(200, text=shell_html))
    respx.post("https://news.google.com/_/DotsSplashUi/data/batchexecute").mock(
        side_effect=httpx.ConnectError("boom")
    )

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved is None


@pytest.mark.asyncio
@respx.mock
async def test_resolve_returns_none_when_batchexecute_response_is_malformed():
    google_url = "https://news.google.com/rss/articles/CBMi_shell_bad_body?oc=5"
    shell_html = (
        '<c-wiz><div jscontroller="aLI87" data-n-a-ts="123" data-n-a-sg="sig"></div></c-wiz>'
    )
    respx.get(google_url).mock(return_value=httpx.Response(200, text=shell_html))
    respx.post("https://news.google.com/_/DotsSplashUi/data/batchexecute").mock(
        return_value=httpx.Response(200, text="not the expected batchexecute format at all")
    )

    async with httpx.AsyncClient() as client:
        resolved = await resolve_google_news_url(client, google_url, _fast_limiter())

    assert resolved is None
