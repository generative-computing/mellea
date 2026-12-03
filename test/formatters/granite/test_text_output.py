# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter functions whose io.yaml declares `output: {type: text}`.

The result processor returns a text adapter's content as written, with no JSON
round trip, and rejects a response with no text in it (issue #1875).
"""

import pytest

from mellea.formatters.granite.base.types import ChatCompletionResponse
from mellea.formatters.granite.intrinsics.output import IntrinsicsResultProcessor

_TEXT_CONFIG = {
    "model": None,
    "response_format": None,
    "instruction": None,
    "parameters": None,
    "sentence_boundaries": None,
    "docs_as_message": None,
    "transformations": None,
    "output": {"type": "text"},
}


def _response(content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse.model_validate(
        {
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}}
            ]
        }
    )


def _processed(content: str) -> str | None:
    processor = IntrinsicsResultProcessor(config_dict=_TEXT_CONFIG)
    return processor.transform(_response(content)).choices[0].message.content


@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_text_output_rejects_empty_text(content):
    with pytest.raises(ValueError, match="no text"):
        _processed(content)
