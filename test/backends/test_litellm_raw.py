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


# vLLM >= 0.11 reads `structured_outputs`, vLLM < 0.12 reads `guided_json`.
SCHEMA_BODY = {
    "structured_outputs": {"json": Answer.model_json_schema()},
    "guided_json": Answer.model_json_schema(),
}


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
    model_id: str = "hosted_vllm/qwen3",
    base_url: str | None = "http://localhost:9997",
    backend_options: dict | None = None,
) -> dict[str, Any]:
    backend = LiteLLMBackend(
        model_id=model_id, base_url=base_url, model_options=backend_options
    )
    with (
        patch("litellm.atext_completion", new_callable=AsyncMock) as mock_complete,
        patch("requests.get") as http_get,
    ):
        mock_complete.return_value = _mock_response(1)
        await backend.generate_from_raw(
            [CBlock("what is 1+1?")],
            SimpleContext(),
            format=format,
            model_options=model_options,
        )
    assert mock_complete.called, "litellm.atext_completion was never called"
    http_get.assert_not_called()  # no /version probe before the completion
    return dict(mock_complete.call_args.kwargs)


async def test_generate_from_raw_sends_schema_under_both_vllm_keys() -> None:
    kwargs = await _raw_call_kwargs(format=Answer)
    assert kwargs["extra_body"] == SCHEMA_BODY
    assert kwargs["api_base"] == "http://localhost:9997"


async def test_generate_from_raw_merges_format_with_caller_extra_body() -> None:
    caller_extra_body = {"top_k": 5}
    kwargs = await _raw_call_kwargs(
        model_options={"extra_body": caller_extra_body}, format=Answer
    )
    assert kwargs["extra_body"] == {**SCHEMA_BODY, "top_k": 5}
    assert caller_extra_body == {"top_k": 5}, "caller's extra_body was mutated"


async def test_generate_from_raw_without_format_sends_no_schema() -> None:
    kwargs = await _raw_call_kwargs(model_options={"extra_body": {"top_k": 5}})
    assert kwargs["extra_body"] == {"top_k": 5}


async def test_generate_from_raw_env_var_api_base_gets_structured_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No base_url: LiteLLM routes hosted_vllm/ to HOSTED_VLLM_API_BASE itself.
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://vllm.example:8000/v1")
    kwargs = await _raw_call_kwargs(format=Answer, base_url=None)
    assert kwargs["api_base"] is None
    assert kwargs["extra_body"] == SCHEMA_BODY


async def test_generate_from_raw_sends_schema_to_official_openai() -> None:
    # Deliberate: api.openai.com rejects the unknown fields with a 400, which
    # beats silently returning unconstrained text. OpenAIBackend does the same.
    kwargs = await _raw_call_kwargs(
        format=Answer, model_id="openai/gpt-3.5-turbo-instruct", base_url=None
    )
    assert kwargs["extra_body"] == SCHEMA_BODY


async def test_generate_from_raw_applies_construction_extra_body() -> None:
    kwargs = await _raw_call_kwargs(
        format=Answer,
        model_options={"extra_body": {"top_k": 5}},
        backend_options={"extra_body": {"top_k": 3, "min_p": 0.1}},
    )
    # Construction default < schema < per-call caller value, as on the chat path.
    assert kwargs["extra_body"] == {"min_p": 0.1, **SCHEMA_BODY, "top_k": 5}
