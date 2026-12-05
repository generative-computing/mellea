# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter functions whose io.yaml declares `output: {type: text}`.

The result processor returns a text adapter's content as written, with no JSON
round trip, and rejects a response with no text in it (issue #1875).
"""

import pytest

from mellea.formatters.granite.base.types import ChatCompletionResponse
from mellea.formatters.granite.intrinsics.output import IntrinsicsResultProcessor
from mellea.formatters.granite.intrinsics.util import make_config_dict, output_type

_REQUIRED = {"model": None, "response_format": None, "transformations": None}


def test_make_config_dict_accepts_output(tmp_path):
    """An io.yaml may declare what its adapter writes (`output`); one that
    does not gets `output: None`, as every optional field."""
    io_yaml = tmp_path / "io.yaml"
    io_yaml.write_text(
        "model: null\nresponse_format: null\ntransformations: null\n"
        "output:\n  type: text\n"
    )
    assert make_config_dict(config_file=io_yaml)["output"] == {"type": "text"}
    assert make_config_dict(config_dict=_REQUIRED)["output"] is None


def test_make_config_dict_rejects_a_mistyped_output():
    with pytest.raises(ValueError, match="'output' must be"):
        make_config_dict(config_dict={**_REQUIRED, "output": "text"})


def test_make_config_dict_rejects_text_with_a_response_format():
    with pytest.raises(ValueError, match="response_format"):
        make_config_dict(
            config_dict={
                **_REQUIRED,
                "output": {"type": "text"},
                "response_format": '{"type": "object"}',
            }
        )


def test_make_config_dict_rejects_text_with_transformations():
    with pytest.raises(ValueError, match="transformations"):
        make_config_dict(
            config_dict={
                **_REQUIRED,
                "output": {"type": "text"},
                "transformations": [{"type": "first_token", "labels": ["a", "b"]}],
            }
        )


@pytest.mark.parametrize(
    ("output", "kind"),
    [({"type": "text"}, "text"), ({"type": "json"}, "json"), (None, "json")],
)
def test_output_type(output, kind):
    """What an adapter writes: text only when its io.yaml says so, JSON
    otherwise (every adapter without an `output` field)."""
    assert output_type({**_REQUIRED, "output": output}) == kind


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


# Text that a JSON round trip, or any re-encoding or normalization, would
# change: each must come back byte for byte.
AS_WRITTEN = {
    "plain": "Go after the one who just got you.",
    "quotes_and_newline": 'He said "hold your fire", then\nshot anyway.',
    "object_order_and_spacing": '{"b": 2,  "a": 1}',
    "duplicate_keys": '{"a": 1, "a": 2}',
    "json_string": '"hold your fire"',
    "number_exponent": "1e2",
    "number_trailing_zero": "0.10",
    "negative_zero": "-0",
    "json_true": "true",
    "json_null": "null",
    "array": "[1, 2]",
    "whitespace_around_json": " 42 \n",
    "non_ascii": "café, naïve, Zürich",
    "emoji": "\U0001f3af nice shot",
    "composed_accent": "caf\u00e9",  # é, one code point
    "decomposed_accent": "cafe\u0301",  # e and a combining accent
    "literal_escapes": "line\\nbreak and \\u00e9",
    "other_scripts": "こんにちは مرحبا",
    "line_endings_and_tabs": "a\r\nb\tc ",
}
AS_WRITTEN_CASES = pytest.mark.parametrize(
    "content", list(AS_WRITTEN.values()), ids=list(AS_WRITTEN)
)


@AS_WRITTEN_CASES
def test_text_output_returned_as_written(content):
    """A text adapter's content comes back exactly as written: never parsed,
    re-encoded or normalized, even when it happens to be valid JSON."""
    assert _processed(content) == content


@AS_WRITTEN_CASES
def test_text_output_survives_serialization(content):
    """The processed response, serialized and read back (as across a process
    or the wire), still holds the content as written."""
    out = IntrinsicsResultProcessor(config_dict=_TEXT_CONFIG).transform(
        _response(content)
    )
    again = ChatCompletionResponse.model_validate_json(out.model_dump_json())
    assert again.choices[0].message.content == content


@AS_WRITTEN_CASES
def test_text_contract_wraps_as_written(content):
    """The text contract, which shapes what `call_intrinsic` returns, wraps the
    content unchanged."""
    from mellea.backends.adapters.io_contracts import io_contract_for

    contract = io_contract_for("my_text_adapter", _TEXT_CONFIG)
    assert contract.parse(_processed(content)) == {"text": content}


def test_text_output_keeps_logprobs():
    """A text result keeps its log-probabilities: they match the content as
    written (a JSON result's do not: its rules rewrite the content)."""
    lp = {
        "content": [
            {"token": "Hi", "logprob": -0.1, "top_logprobs": []},
            {"token": ".", "logprob": -0.3, "top_logprobs": []},
        ]
    }
    response = ChatCompletionResponse.model_validate(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi."},
                    "logprobs": lp,
                }
            ]
        }
    )
    out = IntrinsicsResultProcessor(config_dict=_TEXT_CONFIG).transform(response)
    kept = out.choices[0].model_dump()["logprobs"]["content"]
    assert [t["logprob"] for t in kept] == [-0.1, -0.3]
    assert "".join(t["token"] for t in kept) == out.choices[0].message.content


def test_io_contract_for_picks_by_name_then_output():
    """io_contract_for: a catalogue adapter keeps its built-in contract; any
    other adapter gets the text contract when its io.yaml declares text, and
    the generic JSON one otherwise (or with no io.yaml at all)."""
    from mellea.backends.adapters.io_contracts import get_io_contract, io_contract_for

    assert io_contract_for("answerability", None) is get_io_contract("answerability")
    text = io_contract_for("my_text_adapter", _TEXT_CONFIG)
    assert text.parse("hi there") == {"text": "hi there"}
    for config in ({**_REQUIRED, "output": None}, None):
        generic = io_contract_for("my_json_adapter", config)
        assert generic.parse('{"x": 1}') == {"x": 1}
        with pytest.raises(ValueError):
            generic.parse("hi there")


def test_io_contract_for_rejects_a_text_io_yaml_for_a_builtin():
    from mellea.backends.adapters.io_contracts import io_contract_for

    with pytest.raises(ValueError, match="built-in JSON contract"):
        io_contract_for("answerability", _TEXT_CONFIG)
