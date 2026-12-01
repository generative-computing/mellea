# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter-function formatting over conversations that contain tool calls.

Tool-call-only assistant turns arrive in the OpenAI format (`content: None`,
nested `tool_calls`); these tests pin that the Granite types accept them and
that the rewriter and result processor skip their missing text (issue #1874).
"""

import copy
import json

import pydantic
import pytest

from mellea.formatters.granite.base.types import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionResponse,
)
from mellea.formatters.granite.intrinsics.input import IntrinsicsRewriter
from mellea.formatters.granite.intrinsics.output import IntrinsicsResultProcessor

_TOOL_CALL = {
    "id": "w1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}

_MESSAGES = [
    {"role": "user", "content": "What's the weather in Paris? I am going there."},
    {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]},
    {"role": "tool", "content": "18C. Sunny.", "tool_call_id": "w1"},
    {"role": "assistant", "content": "It is 18C and sunny in Paris."},
]

_BASE_CONFIG = {"model": None, "response_format": None, "transformations": None}

_CONTEXT_ATTRIBUTION_CONFIG = {
    "model": None,
    "response_format": None,
    "instruction": None,
    "parameters": None,
    "sentence_boundaries": {"all_but_last_message": "c", "last_message": "r"},
    "docs_as_message": None,
    "transformations": [
        {"type": "explode", "input_path": [], "target_field": "c"},
        {
            "type": "decode_sentences",
            "input_path": [None, "c"],
            "source": ["all_but_last_message"],
            "output_names": {
                "message_index": "attribution_msg_index",
                "text": "attribution_text",
            },
        },
    ],
}


def _chat_completion() -> ChatCompletion:
    return ChatCompletion.model_validate({"messages": copy.deepcopy(_MESSAGES)})


def test_tool_call_turn_parses_in_openai_format():
    message = _chat_completion().messages[1]
    assert isinstance(message, AssistantMessage)
    assert message.content is None
    assert message.tool_calls is not None
    assert message.tool_calls[0].function.name == "get_weather"
    assert message.tool_calls[0].function.arguments == '{"city": "Paris"}'


def test_flat_tool_call_format_is_rejected():
    flat = {"id": "w1", "name": "get_weather", "arguments": {"city": "Paris"}}
    with pytest.raises(pydantic.ValidationError):
        ChatCompletion.model_validate(
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [flat]}]}
        )


def test_history_sentence_marking_skips_tool_call_turn():
    rewriter = IntrinsicsRewriter(
        config_dict={
            **_BASE_CONFIG,
            "sentence_boundaries": {"all_but_last_message": "c"},
        }
    )
    rewritten = rewriter.transform(_chat_completion())
    contents = [m.content for m in rewritten.messages]
    assert contents[1] is None
    # Numbering runs on across the tool-call turn without a gap.
    assert contents[0].startswith("<c0>") and "<c1>" in contents[0]
    assert contents[2].startswith("<c2>") and "<c3>" in contents[2]


def test_invocation_marker_count_ignores_tool_call_turn():
    rewriter = IntrinsicsRewriter(
        config_dict={
            **_BASE_CONFIG,
            "invocation_text": "<decide>",
            "instruction": "Answer now. <decide>",
        }
    )
    rewritten = rewriter.transform(_chat_completion())
    assert rewritten.messages[-1].content == "Answer now. <decide>"


def test_last_message_marking_rejects_tool_call_only_turn():
    rewriter = IntrinsicsRewriter(
        config_dict={**_BASE_CONFIG, "sentence_boundaries": {"last_message": "r"}}
    )
    chat_completion = ChatCompletion.model_validate(
        {"messages": copy.deepcopy(_MESSAGES[:2])}
    )
    with pytest.raises(ValueError, match="no text content"):
        rewriter.transform(chat_completion)


def test_decode_history_sentences_skips_tool_call_turn():
    rewritten = IntrinsicsRewriter(config_dict=_CONTEXT_ATTRIBUTION_CONFIG).transform(
        _chat_completion()
    )
    # <c2> is the first sentence of the tool result, message index 2.
    model_output = ChatCompletionResponse.model_validate(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps([{"r": 0, "c": [2]}]),
                    },
                }
            ]
        }
    )
    processor = IntrinsicsResultProcessor(config_dict=_CONTEXT_ATTRIBUTION_CONFIG)
    result = processor.transform(model_output, rewritten)
    content = result.choices[0].message.content
    assert content is not None
    records = json.loads(content)
    assert [r["attribution_msg_index"] for r in records] == [2]
    assert records[0]["attribution_text"].startswith("18C.")


@pytest.mark.parametrize("role", ["user", "system", "tool"])
def test_only_assistant_turns_may_lack_content(role):
    message = {"role": role, "content": None}
    if role == "tool":
        message["tool_call_id"] = "w1"
    with pytest.raises(pydantic.ValidationError):
        ChatCompletion.model_validate({"messages": [message]})


def test_request_assistant_turn_needs_content_or_tool_calls():
    with pytest.raises(pydantic.ValidationError, match="neither content nor tool"):
        ChatCompletion.model_validate(
            {"messages": [{"role": "user", "content": "Hi."}, {"role": "assistant"}]}
        )


def test_response_without_content_still_parses():
    # A server may strip a response's content; the result processor's
    # logprobs workaround recovers it, so parsing must not reject it.
    response = ChatCompletionResponse.model_validate(
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": None}}]}
    )
    assert response.choices[0].message.content is None


_ID_LESS_TOOL_CALL = {
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


def test_tool_result_without_id_validates():
    # Hugging Face and Ollama tool calls usually carry no id, so neither does
    # the tool result answering them (review of #1877).
    from mellea.helpers.openai_compatible_helpers import message_to_openai_message
    from mellea.stdlib.components import Message

    msgs = [
        Message("user", "What's the weather in Paris?"),
        Message("assistant", "", tool_calls=[_ID_LESS_TOOL_CALL]),
        Message("tool", "sunny"),
        Message("assistant", "It is sunny."),
    ]
    dicts = [message_to_openai_message(m) for m in msgs]
    assert "tool_call_id" not in dicts[2]
    parsed = ChatCompletion.model_validate({"messages": dicts})
    assert parsed.messages[2].tool_call_id is None
