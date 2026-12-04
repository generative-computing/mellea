# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the map / accumulate / reduce functions — fake steps, no LLM."""

import asyncio
import time
from contextlib import aclosing, closing
from unittest.mock import MagicMock

import pytest

from mellea.stdlib.context import SimpleContext
from mellea.stdlib.functional import (
    aprompt_accumulate,
    aprompt_each,
    aprompt_reduce,
    aprompt_tree_reduce,
    prompt_accumulate,
    prompt_each,
    prompt_reduce,
    prompt_tree_reduce,
)

CTX = SimpleContext()
BACKEND = MagicMock()


def double(item, ctx, backend):
    return item * 2, ctx


async def adouble(item, ctx, backend):
    return item * 2, ctx


def total(group, ctx, backend):
    return sum(group), ctx


async def atotal(group, ctx, backend):
    return sum(group), ctx


# --- map ---


@pytest.mark.parametrize("workers", [1, 4])
def test_each_in_order(workers):
    def slow_first(item, ctx, backend):
        time.sleep(0.05 if item == 0 else 0)
        return item, ctx

    out = prompt_each(slow_first, range(10), CTX, BACKEND, workers=workers)
    assert list(out) == list(range(10))


def test_each_is_lazy():
    calls = []

    def step(item, ctx, backend):
        calls.append(item)
        return item, ctx

    out = prompt_each(step, range(3), CTX, BACKEND)
    assert calls == []
    assert list(out) == [0, 1, 2]


def test_each_closing_skips_queued_items():
    calls = []

    def step(item, ctx, backend):
        calls.append(item)
        return item, ctx

    with closing(prompt_each(step, range(100), CTX, BACKEND, workers=1)) as out:
        assert next(out) == 0
    assert len(calls) <= 3  # first item plus at most the 2N window


def test_each_error_surfaces_at_item_position():
    def step(item, ctx, backend):
        if item == 2:
            raise RuntimeError("boom")
        return item, ctx

    out = prompt_each(step, range(5), CTX, BACKEND, workers=2)
    assert [next(out), next(out)] == [0, 1]
    with pytest.raises(RuntimeError, match="boom"):
        next(out)


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: prompt_each(double, "abc", CTX, BACKEND), TypeError),
        (lambda: prompt_each(double, [1], CTX, BACKEND, workers=0), ValueError),
        (lambda: aprompt_each(adouble, b"abc", CTX, BACKEND), TypeError),
        (lambda: aprompt_each(adouble, [1], CTX, BACKEND, concurrency=0), ValueError),
        (lambda: prompt_reduce(total, [], CTX, BACKEND), ValueError),
        (lambda: prompt_tree_reduce(total, [1], CTX, BACKEND, fan_in=1), ValueError),
        (lambda: prompt_tree_reduce(total, [], CTX, BACKEND, fan_in=2), ValueError),
    ],
)
def test_bad_arguments_raise_at_call_time(call, error):
    with pytest.raises(error):
        call()


# --- accumulate ---


def test_accumulate_threads_state_lazily():
    calls = []

    def step(item, state, backend):
        calls.append(item)
        return state + item, state + item

    out = prompt_accumulate(step, [1, 2, 3], 10, BACKEND)
    assert calls == []
    assert next(out) == 11
    assert calls == [1]
    assert list(out) == [13, 16]


# --- reduce ---


def test_reduce_makes_one_call():
    step = MagicMock(side_effect=total)
    assert prompt_reduce(step, iter([1, 2, 3]), CTX, BACKEND) == 6
    assert step.call_count == 1


def test_tree_reduce_calls_step_on_every_group():
    step = MagicMock(side_effect=total)
    assert prompt_tree_reduce(step, range(10), CTX, BACKEND, fan_in=3, workers=2) == 45
    assert step.call_count == 7  # 4 + 2 + 1 groups
    step.reset_mock()
    assert prompt_tree_reduce(step, [5], CTX, BACKEND, fan_in=3) == 5
    assert step.call_count == 1


# --- async ---


async def agen(n):
    for i in range(n):
        yield i


@pytest.mark.asyncio
async def test_aeach_in_order_with_async_items():
    async def step(item, ctx, backend):
        await asyncio.sleep(0.05 if item == 0 else 0)
        return item, ctx

    out = aprompt_each(step, agen(10), CTX, BACKEND, concurrency=4)
    assert [x async for x in out] == list(range(10))


@pytest.mark.asyncio
async def test_aeach_aclosing_cancels_running_calls():
    cancelled = []

    async def step(item, ctx, backend):
        try:
            await asyncio.sleep(10 if item else 0)
        except asyncio.CancelledError:
            cancelled.append(item)
            raise
        return item, ctx

    async with aclosing(
        aprompt_each(step, range(4), CTX, BACKEND, concurrency=2)
    ) as out:
        assert await anext(out) == 0
    assert cancelled == [1, 2]  # item 3 was queued behind the semaphore, never started


@pytest.mark.asyncio
async def test_aaccumulate_and_areduce():
    async def step(item, state, backend):
        return state + item, state + item

    out = aprompt_accumulate(step, [1, 2, 3], 10, BACKEND)
    assert [x async for x in out] == [11, 13, 16]
    assert await aprompt_reduce(atotal, agen(4), CTX, BACKEND) == 6
    with pytest.raises(ValueError):
        await aprompt_reduce(atotal, [], CTX, BACKEND)


@pytest.mark.asyncio
async def test_atree_reduce():
    result = await aprompt_tree_reduce(
        atotal, range(10), CTX, BACKEND, fan_in=3, concurrency=2
    )
    assert result == 45
