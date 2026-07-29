"""Resolve news.google.com/rss/articles/... redirect links to the real
publisher URL (see plan.md risk #1 -- this is the most failure-prone stage,
and it has already shifted once during this build).

Strategies, tried in order:
1. Follow the HTTP redirect chain with a browser-like User-Agent. Some links
   still 30x straight to the publisher.
2. Google now usually serves an interstitial page instead: a JS app shell
   embedding a signed request (`data-n-a-id`/`-ts`/`-sg`) that must be
   exchanged for the real URL via a POST to Google's internal `batchexecute`
   RPC endpoint. This is a reverse-engineered, third-party-documented
   mechanism (see ARCHITECTURE.md), not an official API -- it can break
   again if Google changes the payload shape, which is exactly why it's
   isolated to this one module with a regex fallback below it.
3. Last resort: some older-style links embed the destination URL as
   plaintext inside the base64url-encoded path segment. Regex-scanning the
   decoded bytes for an https? URL costs nothing extra, so it stays as a
   final fallback even though current-format links won't match it.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from urllib.parse import quote

import httpx

from app.discovery.rate_limit import RateLimiter

logger = logging.getLogger(__name__)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_BATCHEXECUTE_URL = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
_RPC_ID = "Fbv4je"

_TS_RE = re.compile(r'data-n-a-ts="([^"]+)"')
_SG_RE = re.compile(r'data-n-a-sg="([^"]+)"')
_URL_IN_BYTES_RE = re.compile(rb"https?://[^\x00-\x20\x7f\"'<>]+")


async def resolve_google_news_url(
    client: httpx.AsyncClient,
    google_url: str,
    limiter: RateLimiter,
    timeout: float = 15.0,
) -> str | None:
    await limiter.acquire()
    try:
        resp = await client.get(google_url, headers=BROWSER_HEADERS, follow_redirects=True, timeout=timeout)
    except httpx.HTTPError as exc:
        logger.warning("redirect fetch failed", extra={"google_url": google_url, "error": str(exc)})
        return decode_embedded_url(google_url)

    final_host = resp.url.host or ""
    if "google.com" not in final_host:
        return str(resp.url)

    if resp.is_error:
        # Not necessarily fatal -- e.g. a 404 for a since-removed article --
        # but worth surfacing distinctly from "page didn't have the expected
        # shape", since a run of these can also mean we're being rate-limited
        # or bot-blocked (plan.md risk #3), not that the article is gone.
        logger.warning(
            "non-2xx response resolving google news redirect",
            extra={"google_url": google_url, "status_code": resp.status_code},
        )

    decoded = await _decode_via_batchexecute(client, google_url, resp.text, limiter, timeout)
    if decoded:
        return decoded

    return decode_embedded_url(google_url)


def _extract_base64_str(google_url: str) -> str:
    path = httpx.URL(google_url).path
    return path.rsplit("/", 1)[-1]


async def _decode_via_batchexecute(
    client: httpx.AsyncClient,
    google_url: str,
    html: str,
    limiter: RateLimiter,
    timeout: float,
) -> str | None:
    ts_match, sg_match = _TS_RE.search(html), _SG_RE.search(html)
    if not (ts_match and sg_match):
        return None
    timestamp, signature = ts_match.group(1), sg_match.group(1)
    base64_str = _extract_base64_str(google_url)

    # "US:en" here is a fixed template field in the RPC payload, not the
    # locale of the article being decoded -- verified live against both
    # target languages (JA and HU query batches both resolved correctly
    # end-to-end; see ARCHITECTURE.md).
    inner_req = (
        '["garturlreq",[["X","X",["X","X"],null,null,1,1,"US:en",null,1,'
        "null,null,null,null,null,0,1],"
        '"X","X",1,[1,1,1],1,1,null,0,0,null,0],'
        f'"{base64_str}",{timestamp},"{signature}"]'
    )
    body = "f.req=" + quote(json.dumps([[[_RPC_ID, inner_req]]]))

    await limiter.acquire()
    try:
        resp = await client.post(
            _BATCHEXECUTE_URL,
            headers={
                "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                "User-Agent": BROWSER_HEADERS["User-Agent"],
            },
            content=body,
            timeout=timeout,
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("batchexecute request failed", extra={"google_url": google_url, "error": str(exc)})
        return None

    try:
        frames = json.loads(resp.text.split("\n\n", 1)[1])
        return json.loads(frames[0][2])[1]
    except (IndexError, ValueError, TypeError) as exc:
        logger.warning("batchexecute response parse failed", extra={"google_url": google_url, "error": str(exc)})
        return None


def decode_embedded_url(google_url: str) -> str | None:
    segment = _extract_base64_str(google_url)
    padded = segment + "=" * (-len(segment) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded)
    except ValueError:
        return None

    match = _URL_IN_BYTES_RE.search(raw)
    if not match:
        return None
    return match.group(0).decode("utf-8", errors="ignore")
