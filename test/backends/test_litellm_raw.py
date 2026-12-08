# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LiteLLMBackend._generate_from_raw request construction.

Mocks `litellm.atext_completion`, so no server is needed.
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import pydantic
import pytest

pytest.importorskip("litellm", reason="litellm not installed — install mellea[litellm]")

from litellm import TextCompletionResponse

from mellea.backends.litellm import LiteLLMBackend
from mellea.core import CBlock
from mellea.stdlib.context import SimpleContext


class Answer(pydantic.BaseModel):
    value: int


def _mock_response(n: int) -> TextCompletionResponse:
    return TextCompletionResponse(
        id="test",
        object="text_completion",
        created=0,
        model="hosted_vllm/qwen3",
        choices=[
            {"text": '{"value": 2}', "index": i, "finish_reason": "stop"}
            for i in range(n)
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )


async def _raw_call_kwargs(
    model_options: dict | None = None, format: type[pydantic.BaseModel] | None = None
) -> dict[str, Any]:
    backend = LiteLLMBackend(
        model_id="hosted_vllm/qwen3", base_url="http://localhost:9997"
    )
    with patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete:
        mock_complete.return_value = _mock_response(1)
        await backend.generate_from_raw(
            [CBlock("what is 1+1?")],
            SimpleContext(),
            format=format,
            model_options=model_options,
        )
    assert mock_complete.called, "litellm.atext_completion was never called"
    return dict(mock_complete.call_args.kwargs)


async def test_generate_from_raw_sends_format_schema_as_guided_json() -> None:
    kwargs = await _raw_call_kwargs(format=Answer)
    assert kwargs["extra_body"]["guided_json"] == Answer.model_json_schema()


async def test_generate_from_raw_merges_format_with_caller_extra_body() -> None:
    caller_extra_body = {"top_k": 5}
    kwargs = await _raw_call_kwargs(
        model_options={"extra_body": caller_extra_body}, format=Answer
    )
    assert kwargs["extra_body"] == {
        "guided_json": Answer.model_json_schema(),
        "top_k": 5,
    }
    assert caller_extra_body == {"top_k": 5}, "caller's extra_body was mutated"


async def test_generate_from_raw_without_format_sends_no_guided_json() -> None:
    kwargs = await _raw_call_kwargs(model_options={"extra_body": {"top_k": 5}})
    assert kwargs["extra_body"] == {"top_k": 5}
