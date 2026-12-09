# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for model-option mapping on LiteLLMBackend._generate_from_raw.

Mocks `litellm.atext_completion` and `litellm.acompletion`, so no server is needed.
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("litellm", reason="litellm not installed — install mellea[litellm]")

from litellm import Choices, Message, ModelResponse, TextCompletionResponse

from mellea.backends import ModelOption
from mellea.backends.litellm import LiteLLMBackend
from mellea.core import CBlock
from mellea.stdlib.components import Message as MelleaMessage
from mellea.stdlib.context import ChatContext, SimpleContext


def _backend() -> LiteLLMBackend:
    return LiteLLMBackend(
        model_id="hosted_vllm/qwen3", base_url="http://localhost:9997"
    )


async def _raw_call_kwargs(model_options: dict) -> dict[str, Any]:
    response = TextCompletionResponse(
        id="test",
        object="text_completion",
        created=0,
        model="hosted_vllm/qwen3",
        choices=[{"text": "hi", "index": 0, "finish_reason": "stop"}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    with patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete:
        mock_complete.return_value = response
        await _backend().generate_from_raw(
            [CBlock("Say hi.")], SimpleContext(), model_options=model_options
        )
    return dict(mock_complete.call_args.kwargs)


@pytest.mark.parametrize(
    "model_options",
    [
        {ModelOption.MAX_NEW_TOKENS: 20},
        {"max_completion_tokens": 20},
        {"max_tokens": 20},
    ],
    ids=["model-option", "max_completion_tokens", "max_tokens"],
)
async def test_generate_from_raw_sends_token_cap_as_max_tokens(
    model_options: dict,
) -> None:
    kwargs = await _raw_call_kwargs(model_options)
    assert kwargs["max_tokens"] == 20
    assert "max_completion_tokens" not in kwargs


async def test_chat_path_still_sends_max_completion_tokens() -> None:
    response = ModelResponse(
        id="test",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content="ok", role="assistant"),
            )
        ],
        created=0,
        model="hosted_vllm/qwen3",
        object="chat.completion",
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acomplete:
        mock_acomplete.return_value = response
        mot = await _backend()._generate_from_chat_context_standard(
            CBlock("Test"),
            ChatContext().add(MelleaMessage("user", "Hello")),
            model_options={ModelOption.MAX_NEW_TOKENS: 20},
        )
        await mot.avalue()
    kwargs = mock_acomplete.call_args.kwargs
    assert kwargs["max_completion_tokens"] == 20
    assert "max_tokens" not in kwargs
