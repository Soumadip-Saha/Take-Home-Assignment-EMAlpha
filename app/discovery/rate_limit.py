"""Minimal token-spacing rate limiter for outbound requests to news.google.com.

Google News RSS has no published quota or SLA (see plan.md risk #3) -- this
is our own politeness/backoff protection, not a correctness requirement.
"""
from __future__ import annotations

import asyncio
import random
import time


class RateLimiter:
    def __init__(self, rate_per_sec: float, jitter: float = 0.2) -> None:
        self._interval = 1.0 / rate_per_sec if rate_per_sec > 0 else 0.0
        self._jitter = jitter
        self._lock = asyncio.Lock()
        self._last_request: float | None = None

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            if self._last_request is not None:
                wait = self._last_request + self._interval - now
                if wait > 0:
                    await asyncio.sleep(wait + random.uniform(0, self._interval * self._jitter))
            self._last_request = time.monotonic()
