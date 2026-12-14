# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map and tree reduce over LLM calls.

These functions run a model call over many items and combine the results. You write
a *step*: an `async def` function that takes an item, calls the model (usually through
`ainstruct`) and returns `(output, context)`. The functions here handle iteration,
ordering, concurrency, early stopping and grouping, and never read items or outputs.

| Operation | Function | Execution |
| --- | --- | --- |
| map | `map_items` | concurrent, bounded, results in input order |
| tree reduce | `tree_combine_items` | one concurrent map per level |

The API is async only. From sync code, wrap the call in `asyncio.run(...)`.

A step must return a finished value (pass `await_result=True` or a strategy to
`aact` / `ainstruct`), must handle its own errors, and, for tree reduce, must not depend on
how items are grouped.
"""

from __future__ import annotations

import asyncio
import inspect
from collections import deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
)
from typing import Any, TypeVar

from ..core import Backend, Context, ModelOutputThunk

__all__ = ["MapStep", "map_items", "tree_combine_items"]

ItemT = TypeVar("ItemT")
OutT = TypeVar("OutT")

MapStep = Callable[[ItemT, Context, Backend], Awaitable[tuple[OutT, Context]]]


def _check(items: object, concurrency: int, fan_in: int = 2) -> None:
    """Validate the arguments shared by `map_items` and `tree_combine_items`."""
    if isinstance(items, (str, bytes)):
        raise TypeError("items must be an iterable of items, not str or bytes")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if fan_in < 2:
        raise ValueError("fan_in must be >= 2")


async def _aiter(
    items: Iterable[ItemT] | AsyncIterable[ItemT],
) -> AsyncGenerator[ItemT, None]:
    if isinstance(items, AsyncIterable):
        async for item in items:
            yield item
    else:
        for item in items:
            yield item


async def _run_step(ret: Any) -> tuple[Any, Any]:
    """Await one step call, rejecting a sync step or an output still running."""
    if not inspect.isawaitable(ret):
        raise TypeError(
            "step returned a value instead of an awaitable; the step must be an "
            "`async def` function"
        )
    out, rest = await ret
    if isinstance(out, ModelOutputThunk) and not out.is_computed():
        raise TypeError(
            "step returned an uncomputed ModelOutputThunk, so its request runs after "
            "the concurrency limit has released; pass await_result=True (or a strategy) "
            "to aact / ainstruct"
        )
    return out, rest


def map_items(
    step: MapStep[ItemT, OutT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    concurrency: int = 1,
) -> AsyncGenerator[OutT, None]:
    """Call `step` on every item and yield the outputs lazily, in input order.

    Nothing runs until iteration starts. At most `concurrency` calls run at once, and
    at most `2 * concurrency` results are held ahead of the consumer. New calls start
    only while the consumer is waiting for the next result, never while it is
    handling one, so a slow item does not leave the other slots idle and a stopped
    consumer does not start new calls. Every step receives the same `context`; the
    context each step returns is discarded.

    To stop early, wrap the result in `contextlib.aclosing`: running calls are
    cancelled and no new calls start. Breaking out of the loop without `aclosing`
    starts no new calls either, but the calls already running (at most
    `concurrency`) finish before their results are discarded.

    A step must return finished values: a `ModelOutputThunk` that is still running
    raises `TypeError`, so call `aact` / `ainstruct` with `await_result=True` or a
    strategy (`ainstruct`'s default strategy already waits). A step
    that calls `aact` with a non-`SimpleContext` should pass
    `silence_context_type_warning=True`; `ainstruct` does not expose this option.

    Args:
        step: Coroutine function `(item, context, backend) -> (output, context)`,
            usually a wrapper around `ainstruct`.
        items: The items to process, sync or async; consumed once.
        context: Base context passed to every step.
        backend: Backend passed to every step.
        concurrency: Maximum number of concurrent calls.

    Yields:
        OutT: The step outputs, in input order.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `concurrency` is less than 1.
    """
    _check(items, concurrency)

    async def run() -> AsyncGenerator[OutT, None]:
        async def call(item: ItemT) -> OutT:
            return (await _run_step(step(item, context, backend)))[0]

        source = _aiter(items)
        exhausted = False
        # Tasks in input order: finished ones not yet yielded, then running ones.
        pending = deque[asyncio.Task[OutT]]()

        async def fill() -> None:
            # Start calls up to the limits. Called only while the consumer waits, so
            # a consumer that stops pulling never causes a new call to start.
            nonlocal exhausted
            while not exhausted and len(pending) < 2 * concurrency:
                if sum(not t.done() for t in pending) >= concurrency:
                    return
                try:
                    item = await anext(source)
                except StopAsyncIteration:
                    exhausted = True
                    return
                pending.append(asyncio.create_task(call(item)))

        try:
            while True:
                await fill()
                if not pending:
                    return
                head = pending[0]
                while not head.done():
                    running = {t for t in pending if not t.done()}
                    await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                    await fill()  # reuse freed slots while the head is still running
                yield pending.popleft().result()
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)  # cleanup only
            await source.aclose()

    return run()


async def tree_combine_items(
    step: MapStep[list[ItemT], ItemT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    fan_in: int,
    concurrency: int = 1,
) -> ItemT:
    """Reduce `items` to one value by repeatedly reducing groups of `fan_in`.

    Splits the items into ordered groups of `fan_in`, reduces each group with `step`
    (one `map_items` per level) and repeats on the results until one value remains.
    `step` is called on every group, including a group of one, and must not depend on
    how items are grouped; when everything fits in one prompt, call the step once
    yourself. Argument errors raise on `await`.

    Args:
        step: Coroutine function `(group, context, backend) -> (element, context)`
            returning the same type it receives.
        items: The items to reduce, sync or async; consumed once.
        context: Context passed to every step.
        backend: Backend passed to every step.
        fan_in: Group size; at least 2.
        concurrency: Maximum number of concurrent calls per level.

    Returns:
        ItemT: The single remaining value.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `items` is empty, `fan_in` is less than 2 or `concurrency` is
            less than 1.
    """
    _check(items, concurrency, fan_in)
    level = [item async for item in _aiter(items)]
    if not level:
        raise ValueError("items must not be empty")
    while True:
        groups = [level[i : i + fan_in] for i in range(0, len(level), fan_in)]
        level = [
            x
            async for x in map_items(
                step, groups, context, backend, concurrency=concurrency
            )
        ]
        if len(level) == 1:
            return level[0]
