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
    model_options: dict | None = None,
    format: type[pydantic.BaseModel] | None = None,
    *,
    vllm_structured_outputs: bool = False,
    base_url: str | None = "http://localhost:9997",
) -> dict[str, Any]:
    backend = LiteLLMBackend(model_id="hosted_vllm/qwen3", base_url=base_url)
    with (
        patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete,
        patch(
            "mellea.backends.litellm.is_vllm_server_with_structured_output",
            return_value=vllm_structured_outputs,
        ),
    ):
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
    assert kwargs["extra_body"] == {"guided_json": Answer.model_json_schema()}


async def test_generate_from_raw_sends_structured_outputs_to_new_vllm() -> None:
    kwargs = await _raw_call_kwargs(format=Answer, vllm_structured_outputs=True)
    assert kwargs["extra_body"] == {
        "structured_outputs": {"json": Answer.model_json_schema()}
    }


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


async def test_generate_from_raw_probes_vllm_version_once_per_api_base() -> None:
    backend = LiteLLMBackend(
        model_id="hosted_vllm/qwen3", base_url="http://localhost:9997"
    )
    with (
        patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete,
        patch(
            "mellea.backends.litellm.is_vllm_server_with_structured_output",
            return_value=True,
        ) as probe,
    ):
        mock_complete.return_value = _mock_response(1)
        for _ in range(2):
            await backend.generate_from_raw(
                [CBlock("what is 1+1?")], SimpleContext(), format=Answer
            )
        await backend.generate_from_raw(
            [CBlock("what is 1+1?")],
            SimpleContext(),
            format=Answer,
            model_options={"api_base": "http://other:8000/v1"},
        )
    assert [c.args[0] for c in probe.call_args_list] == [
        "http://localhost:9997",
        "http://other:8000/v1",
    ]
    assert mock_complete.call_args.kwargs["api_base"] == "http://other:8000/v1"


async def test_generate_from_raw_without_base_url_skips_probe() -> None:
    backend = LiteLLMBackend(model_id="hosted_vllm/qwen3")
    with (
        patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete,
        patch("mellea.backends.litellm.is_vllm_server_with_structured_output") as probe,
    ):
        mock_complete.return_value = _mock_response(1)
        await backend.generate_from_raw(
            [CBlock("what is 1+1?")], SimpleContext(), format=Answer
        )
    probe.assert_not_called()
    assert mock_complete.call_args.kwargs["extra_body"] == {
        "guided_json": Answer.model_json_schema()
    }


async def test_generate_from_raw_applies_construction_extra_body() -> None:
    backend = LiteLLMBackend(
        model_id="hosted_vllm/qwen3",
        base_url="http://localhost:9997",
        model_options={"extra_body": {"top_k": 3, "min_p": 0.1}},
    )
    with (
        patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete,
        patch(
            "mellea.backends.litellm.is_vllm_server_with_structured_output",
            return_value=False,
        ),
    ):
        mock_complete.return_value = _mock_response(1)
        await backend.generate_from_raw(
            [CBlock("what is 1+1?")],
            SimpleContext(),
            format=Answer,
            model_options={"extra_body": {"top_k": 5}},
        )
    # Construction default < schema < per-call caller value, as on the chat path.
    assert mock_complete.call_args.kwargs["extra_body"] == {
        "min_p": 0.1,
        "guided_json": Answer.model_json_schema(),
        "top_k": 5,
    }
