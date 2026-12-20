# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for WatsonxAIBackend — post_processing shape and ModelOption mapping.

Verifies that the streaming path stores a top-level envelope in mot.raw.response
(`{"choices": [...], "usage": ...}`).  Also explicitly documents that Watsonx
streaming usage is `None` (known limitation, canary test). Covers the
ModelOption.STOP_SEQUENCES mapping round trip and reasoning-content capture
in processing().
No live credentials or API calls are made.
"""

import pytest

pytest.importorskip(
    "ibm_watsonx_ai", reason="ibm_watsonx_ai not installed — install mellea[watsonx]"
)

from unittest.mock import MagicMock, patch

from mellea.backends import ModelOption
from mellea.backends.watsonx import WatsonxAIBackend
from mellea.core.base import CBlock, ModelOutputThunk


def _make_backend(monkeypatch: pytest.MonkeyPatch) -> "WatsonxAIBackend":
    """Build a WatsonxAIBackend with SDK internals mocked out."""
    monkeypatch.delenv("WATSONX_API_KEY", raising=False)
    monkeypatch.delenv("WATSONX_URL", raising=False)
    monkeypatch.delenv("WATSONX_PROJECT_ID", raising=False)
    with (
        patch("mellea.backends.watsonx.Credentials"),
        patch("mellea.backends.watsonx.APIClient"),
        patch("mellea.backends.watsonx.ModelInference"),
    ):
        return WatsonxAIBackend(
            model_id="ibm/granite-4-h-small",
            base_url="https://example.com",
            project_id="test-project",
            api_key="fake-key",
        )


def _streaming_chunks() -> list[dict]:
    """Minimal choice-level delta chunks as stored by WatsonxAIBackend.processing().

    Note: Watsonx's processing() appends `chunk["choices"][0]` (the choice dict),
    not the full top-level chunk, so streamed_chunks holds choice-level dicts.
    `chat_completion_delta_merge` then merges these into a single choice dict.
    """
    return [
        {"delta": {"role": "assistant", "content": "hello"}, "finish_reason": None},
        {"delta": {"content": " world"}, "finish_reason": "stop"},
    ]


class TestPostProcessingStreamingShape:
    @pytest.mark.asyncio
    async def test_streaming_response_has_top_level_choices_envelope(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Streaming path stores a top-level envelope with a 'choices' list."""
        backend = _make_backend(monkeypatch)
        mot = ModelOutputThunk(value="hello world")
        mot._call.action = CBlock("q")
        mot._call.model_options = {}
        mot.raw.streamed_chunks = _streaming_chunks()

        await backend.post_processing(
            mot, conversation=[], tools={}, seed=None, _format=None
        )

        response = mot.raw.response
        assert isinstance(response, dict)
        assert "choices" in response
        assert isinstance(response["choices"], list)
        assert len(response["choices"]) == 1

    @pytest.mark.asyncio
    async def test_streaming_response_usage_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Watsonx streaming drops usage — mot.raw.response['usage'] is None.

        This test acts as a canary: if the behaviour changes unexpectedly, it will fail.
        """
        backend = _make_backend(monkeypatch)
        mot = ModelOutputThunk(value="hello world")
        mot._call.action = CBlock("q")
        mot._call.model_options = {}
        mot.raw.streamed_chunks = _streaming_chunks()
        # generation.usage is not pre-populated for Watsonx streaming.

        await backend.post_processing(
            mot, conversation=[], tools={}, seed=None, _format=None
        )

        response = mot.raw.response
        assert isinstance(response, dict)
        assert response["usage"] is None


def _make_watsonx_backend():
    """Construct a WatsonxAIBackend without touching the network."""
    with (
        patch("mellea.backends.watsonx.Credentials", return_value=MagicMock()),
        patch("mellea.backends.watsonx.APIClient", return_value=MagicMock()),
        patch("mellea.backends.watsonx.ModelInference", return_value=MagicMock()),
    ):
        return WatsonxAIBackend(
            model_id="ibm/granite-3-8b-instruct",
            api_key="fake-key",
            base_url="https://example.invalid",
            project_id="fake-project",
        )


@pytest.mark.parametrize(
    "is_chat,native_key", [(True, "stop"), (False, "stop_sequences")]
)
def test_watsonx_stop_sequences_round_trip(is_chat, native_key):
    """Native -> sentinel -> native for both chat (`stop`) and completions (`stop_sequences`)."""
    backend = _make_watsonx_backend()
    stops = ["END", "</s>"]

    simplified = backend._simplify_and_merge(
        {native_key: stops}, is_chat_context=is_chat
    )
    assert simplified[ModelOption.STOP_SEQUENCES] == stops

    backend_specific = backend._make_backend_specific_and_remove(
        {ModelOption.STOP_SEQUENCES: stops}, is_chat_context=is_chat
    )
    assert backend_specific[native_key] == stops
    assert ModelOption.STOP_SEQUENCES not in backend_specific


@pytest.mark.asyncio
async def test_watsonx_processing_non_streaming_captures_reasoning_content():
    backend = _make_watsonx_backend()
    mot = ModelOutputThunk(value=None)

    chunk = {
        "choices": [
            {"message": {"reasoning_content": "trace", "content": "answer content"}}
        ]
    }
    await backend.processing(mot, chunk)

    assert mot.thinking == "trace"
    assert mot._underlying_value == "answer content"
    assert mot.raw.response["choices"][0] == chunk["choices"][0]


@pytest.mark.asyncio
async def test_watsonx_processing_streaming_captures_reasoning_content():
    backend = _make_watsonx_backend()
    mot = ModelOutputThunk(value=None)

    await backend.processing(
        mot, {"choices": [{"delta": {"reasoning_content": "a", "content": "x"}}]}
    )
    await backend.processing(
        mot, {"choices": [{"delta": {"reasoning_content": "b", "content": "y"}}]}
    )

    assert mot.thinking == "ab"
    assert mot._underlying_value == "xy"
    assert len(mot.raw.streamed_chunks) == 2
