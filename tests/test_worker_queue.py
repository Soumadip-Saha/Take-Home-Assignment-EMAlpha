from __future__ import annotations

import asyncio

import pytest

from app.worker.queue import run_bounded


@pytest.mark.asyncio
async def test_processes_every_item_exactly_once():
    seen: list[int] = []

    async def handler(item: int) -> None:
        seen.append(item)

    await run_bounded(list(range(20)), max_concurrent=4, handler=handler)
    assert sorted(seen) == list(range(20))


@pytest.mark.asyncio
async def test_concurrency_never_exceeds_the_bound():
    current = 0
    peak = 0
    lock = asyncio.Lock()

    async def handler(item: int) -> None:
        nonlocal current, peak
        async with lock:
            current += 1
            peak = max(peak, current)
        await asyncio.sleep(0.01)
        async with lock:
            current -= 1

    await run_bounded(list(range(30)), max_concurrent=5, handler=handler)
    assert peak <= 5


@pytest.mark.asyncio
async def test_one_item_failing_does_not_stop_the_others():
    processed: list[int] = []

    async def handler(item: int) -> None:
        if item == 3:
            raise ValueError("boom")
        processed.append(item)

    await run_bounded(list(range(6)), max_concurrent=2, handler=handler)
    assert sorted(processed) == [0, 1, 2, 4, 5]


@pytest.mark.asyncio
async def test_empty_item_list_is_a_no_op():
    calls = 0

    async def handler(item) -> None:
        nonlocal calls
        calls += 1

    await run_bounded([], max_concurrent=4, handler=handler)
    assert calls == 0


@pytest.mark.asyncio
async def test_max_concurrent_larger_than_item_count_is_fine():
    seen: list[int] = []

    async def handler(item: int) -> None:
        seen.append(item)

    await run_bounded([1, 2, 3], max_concurrent=50, handler=handler)
    assert sorted(seen) == [1, 2, 3]
