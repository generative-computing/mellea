# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end checks for `mellea.stdlib.mapreduce` against a real Ollama backend.

These pin the problems reviewers hit when trying the API on Ollama: steps that
return unfinished results, the concurrency limit, early stopping, and using the
async API from a sync session. Assertions check behaviour, not generated text.
"""

import asyncio
from contextlib import aclosing

import pytest

from mellea.backends import ModelOption
from mellea.core import Backend, Context
from mellea.stdlib import functional as func
from mellea.stdlib.components import Instruction
from mellea.stdlib.mapreduce import map_items, tree_combine_items
from mellea.stdlib.session import start_session

pytestmark = [pytest.mark.ollama, pytest.mark.e2e]

WORDS = [f"word{i}" for i in range(12)]


@pytest.fixture(scope="module")
def m_session(gh_run):
    m = start_session(model_options={ModelOption.MAX_NEW_TOKENS: 10})
    yield m
    del m


async def repeat(word: str, ctx: Context, backend: Backend) -> tuple[str, Context]:
    result, new_ctx = await func.ainstruct(f"Repeat this word: {word}", ctx, backend)
    return str(result), new_ctx


async def join(group: list[str], ctx: Context, backend: Backend) -> tuple[str, Context]:
    return " ".join(group), ctx


async def test_map_then_tree_combine(m_session):
    outs = [
        x
        async for x in map_items(
            repeat, WORDS[:4], m_session.ctx, m_session.backend, concurrency=2
        )
    ]
    assert len(outs) == 4
    assert all(isinstance(o, str) for o in outs)
    tree = await tree_combine_items(
        join, outs, m_session.ctx, m_session.backend, fan_in=3
    )
    assert isinstance(tree, str)


@pytest.mark.parametrize("concurrency", [1, 3])
async def test_concurrency_limit_holds_for_real_requests(m_session, concurrency):
    state = {"now": 0, "peak": 0}

    async def step(word, ctx, backend):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        try:
            return await repeat(word, ctx, backend)
        finally:
            state["now"] -= 1

    out = map_items(
        step, WORDS[:6], m_session.ctx, m_session.backend, concurrency=concurrency
    )
    assert len([x async for x in out]) == 6
    assert 1 <= state["peak"] <= concurrency


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda w, c, b: func.aact(Instruction(f"Repeat: {w}"), c, b),
            id="aact-default",
        ),
        pytest.param(
            lambda w, c, b: func.ainstruct(f"Repeat: {w}", c, b, strategy=None),
            id="ainstruct-no-strategy",
        ),
    ],
)
async def test_unfinished_result_fails_loudly(m_session, call):
    # Reviewer case: these return a thunk still running in the background, which
    # silently bypassed the concurrency limit.
    out = map_items(call, WORDS[:2], m_session.ctx, m_session.backend)
    with pytest.raises(TypeError, match="await_result"):
        [x async for x in out]


async def test_aact_with_await_result_works(m_session):
    async def step(word, ctx, backend):
        thunk, new_ctx = await func.aact(
            Instruction(f"Repeat: {word}"), ctx, backend, await_result=True
        )
        return thunk, new_ctx

    outs = [
        x
        async for x in map_items(
            step, WORDS[:2], m_session.ctx, m_session.backend, concurrency=2
        )
    ]
    assert all(o.is_computed() for o in outs)


@pytest.mark.parametrize("use_aclosing", [False, True], ids=["bare-break", "aclosing"])
async def test_early_stop_starts_no_new_calls(m_session, use_aclosing):
    # Reviewer case: with the generator held in a variable, a bare `break` kept
    # starting queued calls (4 done at the break, 8 shortly after).
    started = []

    async def step(word, ctx, backend):
        started.append(word)
        return await repeat(word, ctx, backend)

    out = map_items(step, WORDS, m_session.ctx, m_session.backend, concurrency=3)
    if use_aclosing:
        async with aclosing(out) as it:
            async for _ in it:
                break
    else:
        async for _ in out:
            break
    await asyncio.sleep(0)
    at_stop = len(started)
    await asyncio.sleep(3)  # long enough for any running call to finish
    assert len(started) == at_stop
    assert at_stop < len(WORDS)
    await out.aclose()


def test_async_api_from_sync_session(m_session):
    # Sync callers wrap the call in asyncio.run; the session keeps working around it.
    assert isinstance(str(m_session.instruct("Say hi.")), str)

    async def run() -> list[str]:
        return [
            x
            async for x in map_items(
                repeat, WORDS[:2], m_session.ctx, m_session.backend, concurrency=2
            )
        ]

    assert len(asyncio.run(run())) == 2
    assert isinstance(str(m_session.instruct("Say bye.")), str)
    assert len(asyncio.run(run())) == 2
