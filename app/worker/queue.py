"""Generic bounded-concurrency executor: the "asyncio queue" from plan.md's
locked decisions. Pre-populated (the full batch is known upfront -- discovery
already ran), drained by a fixed pool of worker tasks pulling until empty.

This is deliberately generic (no article/DB knowledge) so it's independently
testable for the one property that actually matters here: concurrency never
exceeds the configured bound. Business-level error handling (what a failure
means for an article, how to record it) belongs to the handler passed in;
the outer try/except here is only a last-resort safety net so a genuinely
unexpected bug in one item can never abort the rest of the batch.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def run_bounded(items: list[T], max_concurrent: int, handler: Callable[[T], Awaitable[None]]) -> None:
    queue: asyncio.Queue[T] = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)

    async def worker() -> None:
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                await handler(item)
            except Exception:
                logger.exception("unhandled error processing queue item", extra={"item": repr(item)})
            finally:
                queue.task_done()

    worker_count = max(1, min(max_concurrent, len(items))) if items else 0
    if worker_count == 0:
        return
    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
    await asyncio.gather(*workers)
