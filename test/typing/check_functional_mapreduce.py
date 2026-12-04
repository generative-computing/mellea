# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mypy checks for the map / accumulate / reduce functional APIs."""

from collections.abc import Iterator, Sequence
from typing import assert_type, cast

from mellea.core import Backend, Context
from mellea.stdlib.functional import (
    prompt_accumulate,
    prompt_each,
    prompt_reduce,
    prompt_tree_reduce,
)

ctx = cast(Context, None)
backend = cast(Backend, None)


def to_len(item: str, c: Context, b: Backend) -> tuple[int, Context]: ...
def join(group: Sequence[str], c: Context, b: Backend) -> tuple[str, Context]: ...
def count(group: Sequence[int], c: Context, b: Backend) -> tuple[str, Context]: ...
def note(item: str, state: list[str], b: Backend) -> tuple[int, list[str]]: ...


def check_each() -> None:
    assert_type(prompt_each(to_len, ["a"], ctx, backend), Iterator[int])


def check_reduce_changes_type() -> None:
    assert_type(prompt_reduce(count, [1], ctx, backend), str)


def check_tree_reduce_keeps_type() -> None:
    assert_type(prompt_tree_reduce(join, ["a"], ctx, backend, fan_in=2), str)
    prompt_tree_reduce(count, [1], ctx, backend, fan_in=2)  # type: ignore[arg-type]


def check_accumulate() -> None:
    assert_type(prompt_accumulate(note, ["a"], ["x"], backend), Iterator[int])
