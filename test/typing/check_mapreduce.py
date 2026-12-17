# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mypy checks for the `map_items` and `tree_combine_items` APIs."""

from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from typing import assert_type, cast

from mellea.core import Backend, Context
from mellea.stdlib.mapreduce import map_items, tree_combine_items

ctx = cast(Context, None)
backend = cast(Backend, None)


async def to_len(item: str, c: Context, b: Backend) -> tuple[int, Context]: ...
async def join(group: Sequence[str], c: Context, b: Backend) -> tuple[str, Context]: ...
async def join_list(
    group: list[str], c: Context, b: Backend
) -> tuple[str, Context]: ...
async def count(
    group: Sequence[int], c: Context, b: Backend
) -> tuple[str, Context]: ...


def check_each() -> None:
    assert_type(map_items(to_len, ["a"], ctx, backend), AsyncGenerator[int, None])


async def check_each_works_with_aclosing() -> None:
    async with aclosing(map_items(to_len, ["a"], ctx, backend)) as out:
        assert_type(out, AsyncGenerator[int, None])


async def check_tree_reduce_keeps_type() -> None:
    assert_type(await tree_combine_items(join, ["a"], ctx, backend, fan_in=2), str)
    await tree_combine_items(count, [1], ctx, backend, fan_in=2)  # type: ignore[arg-type]


async def check_reduce_accepts_list_annotated_step() -> None:
    assert_type(await tree_combine_items(join_list, ["a"], ctx, backend, fan_in=2), str)
