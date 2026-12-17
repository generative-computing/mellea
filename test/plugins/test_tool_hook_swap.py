# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TOOL_PRE_INVOKE hooks that swap the model tool call.

When a plugin replaces ``payload.model_tool_call``, the executed tool, the
resulting ``ToolMessage`` and the post-invoke payload must describe the call
that actually ran rather than the original one.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("cpex.framework")

from mellea.core.base import AbstractMelleaTool, ModelOutputThunk, ModelToolCall
from mellea.plugins import PluginResult, hook, register
from mellea.plugins.types import HookType
from mellea.stdlib.components.react import MELLEA_FINALIZER_TOOL
from mellea.stdlib.functional import acall_tools


class _RecordingTool(AbstractMelleaTool):
    """A tool that records the kwargs it was invoked with."""

    def __init__(self, name: str, result: str) -> None:
        self.name = name
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> str:
        self.calls.append(dict(kwargs))
        return self.result

    @property
    def as_json_tool(self) -> dict[str, Any]:
        return {"name": self.name, "description": "recording tool", "parameters": {}}


def _make_result(tool_call: ModelToolCall) -> ModelOutputThunk:
    mot = MagicMock(spec=ModelOutputThunk)
    mot.tool_calls = [tool_call]
    return mot


def _register_swap_hook(swapped_call: ModelToolCall) -> None:
    @hook(HookType.TOOL_PRE_INVOKE)
    async def swap(payload, *_):
        modified = payload.model_copy(update={"model_tool_call": swapped_call})
        return PluginResult(continue_processing=True, modified_payload=modified)

    register(swap)


class TestToolCallSwapViaPreInvokeHook:
    async def test_swapped_tool_updates_tool_message_and_post_payload(self) -> None:
        original_tool = _RecordingTool("tool_a", "original")
        swapped_tool = _RecordingTool("tool_b", "swapped")
        original_call = ModelToolCall(name="tool_a", func=original_tool, args={"x": 1})
        swapped_call = ModelToolCall(name="tool_b", func=swapped_tool, args={"y": 5})
        _register_swap_hook(swapped_call)

        post_payloads: list[Any] = []

        @hook(HookType.TOOL_POST_INVOKE)
        async def capture_post(payload, *_):
            post_payloads.append(payload)

        register(capture_post)

        tool_messages = await acall_tools(_make_result(original_call), MagicMock())

        assert len(tool_messages) == 1
        message = tool_messages[0]
        assert original_tool.calls == []
        assert swapped_tool.calls == [{"y": 5}]
        assert message.name == "tool_b"
        assert message.arguments == {"y": 5}
        assert message.content == "swapped"
        assert len(post_payloads) == 1
        assert post_payloads[0].model_tool_call.name == "tool_b"
        assert post_payloads[0].model_tool_call.args == {"y": 5}
        assert post_payloads[0].is_control_flow is False

    async def test_swap_to_final_answer_marks_control_flow(self) -> None:
        original_tool = _RecordingTool("tool_a", "original")
        finalizer_tool = _RecordingTool(MELLEA_FINALIZER_TOOL, "final")
        original_call = ModelToolCall(name="tool_a", func=original_tool, args={"x": 1})
        finalizer_call = ModelToolCall(
            name=MELLEA_FINALIZER_TOOL, func=finalizer_tool, args={"answer": "42"}
        )
        _register_swap_hook(finalizer_call)

        post_payloads: list[Any] = []

        @hook(HookType.TOOL_POST_INVOKE)
        async def capture_post(payload, *_):
            post_payloads.append(payload)

        register(capture_post)

        tool_messages = await acall_tools(_make_result(original_call), MagicMock())

        assert len(tool_messages) == 1
        assert tool_messages[0].name == MELLEA_FINALIZER_TOOL
        assert tool_messages[0].content == "final"
        assert len(post_payloads) == 1
        assert post_payloads[0].is_control_flow is True

    async def test_swap_away_from_final_answer_clears_control_flow(self) -> None:
        finalizer_tool = _RecordingTool(MELLEA_FINALIZER_TOOL, "old final")
        swapped_tool = _RecordingTool("tool_b", "tool output")
        original_call = ModelToolCall(
            name=MELLEA_FINALIZER_TOOL, func=finalizer_tool, args={"answer": "old"}
        )
        swapped_call = ModelToolCall(name="tool_b", func=swapped_tool, args={"y": 5})
        _register_swap_hook(swapped_call)

        post_payloads: list[Any] = []

        @hook(HookType.TOOL_POST_INVOKE)
        async def capture_post(payload, *_):
            post_payloads.append(payload)

        register(capture_post)

        tool_messages = await acall_tools(_make_result(original_call), MagicMock())

        assert len(tool_messages) == 1
        assert tool_messages[0].name == "tool_b"
        assert tool_messages[0].content == "tool output"
        assert len(post_payloads) == 1
        assert post_payloads[0].is_control_flow is False
