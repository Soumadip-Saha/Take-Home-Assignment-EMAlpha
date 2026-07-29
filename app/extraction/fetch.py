"""HTTP fetch with retry-then-drop: transient failures (timeouts, 5xx, 429)
are retried with backoff; permanent ones (404, 403 -- paywalls) fail fast
since retrying them wastes a request budget for no benefit.
"""
from __future__ import annotations

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from app.config.settings import ExtractionConfig
from app.discovery.resolve import BROWSER_HEADERS


class FetchError(Exception):
    pass


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


async def fetch_html(client: httpx.AsyncClient, url: str, cfg: ExtractionConfig) -> str:
    retryer = AsyncRetrying(
        # stop_after_attempt counts total attempts, not retries; +1 so
        # "max_retries: N" in config means N retries after the first attempt
        # (N+1 total), matching plan.md's "retry N times, then drop".
        stop=stop_after_attempt(cfg.max_retries + 1),
        wait=wait_exponential(multiplier=cfg.backoff_base_sec, min=cfg.backoff_base_sec),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    try:
        async for attempt in retryer:
            with attempt:
                resp = await client.get(url, headers=BROWSER_HEADERS, timeout=cfg.timeout_sec, follow_redirects=True)
                resp.raise_for_status()
                return resp.text
    except httpx.HTTPError as exc:
        raise FetchError(f"failed to fetch {url}: {exc}") from exc
    raise FetchError(f"failed to fetch {url}: exhausted retries")  # pragma: no cover
