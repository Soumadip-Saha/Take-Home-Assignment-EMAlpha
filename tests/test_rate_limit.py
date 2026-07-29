from __future__ import annotations

import time

import pytest

from app.discovery.rate_limit import RateLimiter


@pytest.mark.asyncio
async def test_disabled_rate_limiter_never_waits():
    limiter = RateLimiter(rate_per_sec=0)
    start = time.monotonic()
    for _ in range(50):
        await limiter.acquire()
    assert time.monotonic() - start < 0.05


@pytest.mark.asyncio
async def test_first_acquire_does_not_wait():
    limiter = RateLimiter(rate_per_sec=1.0)
    start = time.monotonic()
    await limiter.acquire()
    assert time.monotonic() - start < 0.05


@pytest.mark.asyncio
async def test_consecutive_acquires_are_spaced_by_at_least_the_interval():
    rate = 20.0  # interval = 0.05s
    limiter = RateLimiter(rate_per_sec=rate, jitter=0.0)
    start = time.monotonic()
    for _ in range(4):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    # 3 gaps of >= 1/rate between 4 calls
    assert elapsed >= (3 / rate) - 0.01


@pytest.mark.asyncio
async def test_jitter_only_adds_delay_never_reduces_below_interval():
    rate = 40.0  # interval = 0.025s
    limiter = RateLimiter(rate_per_sec=rate, jitter=0.5)
    await limiter.acquire()
    start = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= (1 / rate) - 0.01
