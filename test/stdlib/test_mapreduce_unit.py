# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `map_items` and `tree_combine_items` — fake steps, no LLM."""

import asyncio
import contextvars
from contextlib import aclosing
from unittest.mock import AsyncMock, MagicMock

import pytest

from mellea.core import ModelOutputThunk
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.mapreduce import map_items, tree_combine_items

pytestmark = pytest.mark.asyncio

CTX = SimpleContext()
BACKEND = MagicMock()


async def double(item, ctx, backend):
    return item * 2, ctx


async def total(group, ctx, backend):
    return sum(group), ctx


async def agen(n):
    for i in range(n):
        yield i


def uncomputed_thunk():
    thunk = MagicMock(spec=ModelOutputThunk)
    thunk.is_computed.return_value = False
    return thunk


# --- map ---


@pytest.mark.parametrize("concurrency", [1, 4])
async def test_each_in_order(concurrency):
    async def slow_first(item, ctx, backend):
        await asyncio.sleep(0.05 if item == 0 else 0)
        return item, ctx

    out = map_items(slow_first, range(10), CTX, BACKEND, concurrency=concurrency)
    assert [x async for x in out] == list(range(10))


async def test_each_accepts_async_items():
    out = map_items(double, agen(4), CTX, BACKEND, concurrency=2)
    assert [x async for x in out] == [0, 2, 4, 6]


async def test_each_is_lazy():
    calls = []

    async def step(item, ctx, backend):
        calls.append(item)
        return item, ctx

    out = map_items(step, range(3), CTX, BACKEND)
    await asyncio.sleep(0)
    assert calls == []
    assert [x async for x in out] == [0, 1, 2]


async def test_each_aclosing_cancels_running_calls():
    cancelled = []
    started = []

    async def step(item, ctx, backend):
        started.append(item)
        try:
            await asyncio.sleep(10 if item else 0)
        except asyncio.CancelledError:
            cancelled.append(item)
            raise
        return item, ctx

    async with aclosing(map_items(step, range(4), CTX, BACKEND, concurrency=2)) as out:
        assert await anext(out) == 0
    assert cancelled == [1]  # item 1 was running and is cancelled
    assert 3 not in started  # item 3 was never started; item 2, if created, never ran


async def test_each_aclosing_starts_no_more_steps():
    calls = []

    async def step(item, ctx, backend):
        calls.append(item)
        return item, ctx

    async with aclosing(
        map_items(step, range(100), CTX, BACKEND, concurrency=1)
    ) as out:
        assert await anext(out) == 0
    started = len(calls)
    await asyncio.sleep(0.05)
    assert len(calls) == started <= 2  # at most the 2N window, and nothing after


@pytest.mark.parametrize("concurrency", [1, 4])
async def test_each_stopped_consumer_starts_no_new_steps(concurrency):
    # Reviewer's case: the generator is held in a variable and the consumer stops
    # pulling (a bare `break`). Running steps may finish, but none may start.
    started = []

    async def step(item, ctx, backend):
        started.append(item)
        await asyncio.sleep(0.01)
        return item, ctx

    out = map_items(step, range(50), CTX, BACKEND, concurrency=concurrency)
    assert await anext(out) == 0
    await asyncio.sleep(0)  # let tasks created just before the yield begin
    at_stop = len(started)
    await asyncio.sleep(0.2)  # long enough for every running step to finish
    assert len(started) == at_stop
    assert at_stop <= 2 * concurrency  # never more than the 2N window ahead
    await out.aclose()


async def test_each_slow_head_does_not_idle_other_slots():
    # While the consumer waits on a slow first item, the other slots keep working.
    started = []

    async def step(item, ctx, backend):
        started.append(item)
        await asyncio.sleep(0.2 if item == 0 else 0.01)
        return item, ctx

    out = map_items(step, range(20), CTX, BACKEND, concurrency=2)
    assert await anext(out) == 0
    await asyncio.sleep(0)
    assert len(started) == 4  # item 0 plus 3 more, capped by the 2N window
    await out.aclose()


async def test_each_error_surfaces_at_item_position():
    async def step(item, ctx, backend):
        if item == 2:
            raise RuntimeError("boom")
        return item, ctx

    out = map_items(step, range(5), CTX, BACKEND, concurrency=2)
    assert [await anext(out), await anext(out)] == [0, 1]
    with pytest.raises(RuntimeError, match="boom"):
        await anext(out)


@pytest.mark.parametrize("concurrency", [1, 2, 3])
async def test_each_never_exceeds_concurrency(concurrency):
    state = {"now": 0, "peak": 0}

    async def step(item, ctx, backend):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.02)
        state["now"] -= 1
        return item, ctx

    out = map_items(step, range(12), CTX, BACKEND, concurrency=concurrency)
    assert [x async for x in out] == list(range(12))
    assert state["peak"] == concurrency


async def test_each_step_sees_caller_contextvars():
    var: contextvars.ContextVar[str | None] = contextvars.ContextVar("v", default=None)

    async def read_var(item, ctx, backend):
        return var.get(), ctx

    token = var.set("caller-session")
    try:
        out = map_items(read_var, [1, 2], CTX, BACKEND, concurrency=2)
        assert [x async for x in out] == ["caller-session", "caller-session"]
    finally:
        var.reset(token)


# --- argument and step checks ---


@pytest.mark.parametrize(
    "call",
    [
        lambda: map_items(double, "abc", CTX, BACKEND),
        lambda: map_items(double, b"abc", CTX, BACKEND),
    ],
)
async def test_str_items_raise_type_error_at_call_time(call):
    with pytest.raises(TypeError):
        call()


async def test_tree_reduce_str_items_raise_type_error_on_await():
    with pytest.raises(TypeError):
        await tree_combine_items(total, "abc", CTX, BACKEND, fan_in=2)


async def test_bad_concurrency_raises_at_call_time():
    with pytest.raises(ValueError):
        map_items(double, [1], CTX, BACKEND, concurrency=0)


@pytest.mark.parametrize(
    "make",
    [
        lambda: tree_combine_items(total, [], CTX, BACKEND, fan_in=2),
        lambda: tree_combine_items(total, [1], CTX, BACKEND, fan_in=1),
        lambda: tree_combine_items(total, [1], CTX, BACKEND, fan_in=2, concurrency=0),
    ],
)
async def test_reduce_argument_errors_raise_on_await(make):
    with pytest.raises(ValueError):
        await make()


async def test_sync_step_is_rejected_with_clear_error():
    def sync_step(item, ctx, backend):
        return item, ctx

    with pytest.raises(TypeError, match="async def"):
        [x async for x in map_items(sync_step, [1], CTX, BACKEND)]
    with pytest.raises(TypeError, match="async def"):
        await tree_combine_items(sync_step, [1], CTX, BACKEND, fan_in=2)


async def test_uncomputed_thunk_is_rejected():
    thunk = uncomputed_thunk()

    async def map_step(item, ctx, backend):
        return thunk, ctx

    with pytest.raises(TypeError, match="await_result"):
        [x async for x in map_items(map_step, [1], CTX, BACKEND)]
    with pytest.raises(TypeError, match="await_result"):
        await tree_combine_items(map_step, [1], CTX, BACKEND, fan_in=2)


async def test_computed_thunk_passes():
    thunk = MagicMock(spec=ModelOutputThunk)
    thunk.is_computed.return_value = True

    async def step(item, ctx, backend):
        return thunk, ctx

    assert [x async for x in map_items(step, [1], CTX, BACKEND)] == [thunk]


# --- tree reduce ---


async def test_tree_reduce_calls_step_on_every_group():
    step = AsyncMock(side_effect=total)
    result = await tree_combine_items(
        step, range(10), CTX, BACKEND, fan_in=3, concurrency=2
    )
    assert result == 45
    assert step.await_count == 7  # 4 + 2 + 1 groups
    step.reset_mock()
    assert await tree_combine_items(step, [5], CTX, BACKEND, fan_in=3) == 5
    assert step.await_count == 1


async def test_tree_reduce_accepts_async_items():
    assert await tree_combine_items(total, agen(4), CTX, BACKEND, fan_in=2) == 6
