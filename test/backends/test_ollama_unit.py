# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ollama backend pure-logic helpers — no Ollama server required.

Covers _simplify_and_merge, _make_backend_specific_and_remove,
chat_response_delta_merge, _strip_data_uri_prefix, timeout wiring,
generate_from_raw empty-response handling (#599), and is_model_available
casing, exact-tag matching, and malformed-entry handling.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import ollama
import pytest

from mellea.backends import ModelOption
from mellea.backends.ollama import OllamaModelBackend, chat_response_delta_merge
from mellea.core import CBlock, ModelOutputThunk
from mellea.stdlib.context import SimpleContext


@pytest.fixture
def backend(mock_ollama_backend):
    """Return an OllamaModelBackend with no pre-set model options."""
    return mock_ollama_backend(model_id="granite3.3:8b")


# --- Map consistency ---


def test_from_mellea_keys_are_subset_of_to_mellea_values(backend):
    """Every key in from_mellea must appear as a value in to_mellea (maps agree)."""
    to_values = set(backend.to_mellea_model_opts_map.values())
    from_keys = set(backend.from_mellea_model_opts_map.keys())
    assert from_keys <= to_values, (
        f"from_mellea has keys absent from to_mellea values: {from_keys - to_values}"
    )


# --- _strip_data_uri_prefix ---


def test_strip_data_uri_prefix_removes_prefix():
    """_strip_data_uri_prefix removes data URI prefix from base64 strings."""
    from mellea.backends.ollama import _strip_data_uri_prefix

    images = [
        "data:image/png;base64,iVBORw0KGgo...",
        "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    ]
    result = _strip_data_uri_prefix(images)
    assert result[0] == "iVBORw0KGgo..."
    assert result[1] == "/9j/4AAQSkZJRg..."


def test_strip_data_uri_prefix_handles_already_stripped():
    """_strip_data_uri_prefix leaves already-stripped base64 strings unchanged."""
    from mellea.backends.ollama import _strip_data_uri_prefix

    images = ["iVBORw0KGgo...", "/9j/4AAQSkZJRg..."]
    result = _strip_data_uri_prefix(images)
    assert result[0] == "iVBORw0KGgo..."
    assert result[1] == "/9j/4AAQSkZJRg..."


def test_strip_data_uri_prefix_mixed_input():
    """_strip_data_uri_prefix handles mixed prefixed and unprefixed strings."""
    from mellea.backends.ollama import _strip_data_uri_prefix

    images = [
        "data:image/png;base64,iVBORw0KGgo...",
        "already-stripped-base64",
        "data:image/webp;base64,UklGRiQAAABXRUJQ...",
    ]
    result = _strip_data_uri_prefix(images)
    assert result[0] == "iVBORw0KGgo..."
    assert result[1] == "already-stripped-base64"
    assert result[2] == "UklGRiQAAABXRUJQ..."


def test_strip_data_uri_prefix_empty_list():
    """_strip_data_uri_prefix handles empty list."""
    from mellea.backends.ollama import _strip_data_uri_prefix

    result = _strip_data_uri_prefix([])
    assert result == []


def test_strip_data_uri_prefix_preserves_order():
    """_strip_data_uri_prefix preserves the order of images."""
    from mellea.backends.ollama import _strip_data_uri_prefix

    images = [
        "data:image/png;base64,first",
        "data:image/png;base64,second",
        "data:image/png;base64,third",
    ]
    result = _strip_data_uri_prefix(images)
    assert result == ["first", "second", "third"]


# --- tool schema trimmed by the ollama client (#1696) ---


def _booking_tools():
    """Build the tools the trim-warning tests use, keyed by tool name.

    - `book`: a Pydantic-model parameter. The client drops `properties` and `required`.
    - `book_optional`: a `Model | None` parameter. The client drops `anyOf`.
    - `add`: plain `int` parameters. Nothing nested, so the client drops nothing
      (the control case that must not warn).
    """
    from pydantic import BaseModel

    from mellea.backends.tools import MelleaTool

    class Booking(BaseModel):
        guest_name: str
        nights: int

    # Pydantic-model parameter: the client drops `properties` and `required`.
    def book(booking: Booking) -> str:
        """Book a room.

        Args:
            booking: the booking details
        """
        return "ok"

    # `Model | None` parameter: the client drops `anyOf`, which holds the whole definition.
    def book_optional(backup: Booking | None = None) -> str:
        """Book a fallback room.

        Args:
            backup: a fallback booking
        """
        return "ok"

    # Control case: plain types carry no `properties`/`required`/`anyOf`, so no warning.
    # The body never runs; only the schema built from the signature and docstring matters.
    def add(a: int, b: int) -> int:
        """Add two numbers.

        Args:
            a: first
            b: second
        """
        return a + b

    return {
        t.name: t
        for t in (
            MelleaTool.from_callable(book),
            MelleaTool.from_callable(book_optional),
            MelleaTool.from_callable(add),
        )
    }


def _trim_warnings(caplog):
    """Return the logged messages that are the trim warning, ignoring other log output."""
    return [r.message for r in caplog.records if "ollama` client drops" in r.message]


def test_warns_when_pydantic_model_parameter_is_trimmed(backend, caplog):
    """A Pydantic-model parameter loses `properties`/`required`; the warning names it."""
    import logging

    backend._client = ollama.Client("http://localhost:11434")
    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        backend._warn_if_tool_schema_is_trimmed({"book": tools["book"]})

    (msg,) = _trim_warnings(caplog)
    assert "Tool 'book'" in msg
    assert "`booking` loses ['properties', 'required']" in msg
    assert "localhost:11434/v1" in msg


def test_warns_when_optional_model_parameter_is_trimmed(backend, caplog):
    """`Model | None` loses its `anyOf` branches."""
    import logging

    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        backend._warn_if_tool_schema_is_trimmed(
            {"book_optional": tools["book_optional"]}
        )

    (msg,) = _trim_warnings(caplog)
    assert "`backup` loses ['anyOf']" in msg


def test_no_warning_for_plain_parameters(backend, caplog):
    """Primitive parameters are untouched by the client, so nothing is logged."""
    import logging

    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        backend._warn_if_tool_schema_is_trimmed({"add": tools["add"]})

    assert _trim_warnings(caplog) == []


def test_trim_warning_is_logged_once_per_tool(backend, caplog):
    """Repeated calls for the same tool warn once; a different tool still warns."""
    import logging

    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            backend._warn_if_tool_schema_is_trimmed({"book": tools["book"]})
        assert len(_trim_warnings(caplog)) == 1
        backend._warn_if_tool_schema_is_trimmed(
            {"book_optional": tools["book_optional"]}
        )

    assert len(_trim_warnings(caplog)) == 2


def test_trim_warning_stops_once_client_keeps_the_keywords(
    backend, caplog, monkeypatch
):
    """If a newer `ollama` client declares the keywords, there is nothing to warn about."""
    import logging

    prop = ollama.Tool.Function.Parameters.Property
    keeps_everything = dict.fromkeys(
        [*prop.model_fields, "properties", "required", "anyOf"]
    )
    monkeypatch.setattr(prop, "model_fields", keeps_everything)
    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        backend._warn_if_tool_schema_is_trimmed({"book": tools["book"]})

    assert _trim_warnings(caplog) == []


@pytest.mark.parametrize(
    ("base_url", "env_host", "expected"),
    [
        (None, None, "http://127.0.0.1:11434/v1"),
        (None, "http://gpu-box:11434", "http://gpu-box:11434/v1"),
        ("gpu-box:11434", None, "http://gpu-box:11434/v1"),
        ("example.com", None, "http://example.com:11434/v1"),
        (":56789", None, "http://127.0.0.1:56789/v1"),
        ("example.com/path", None, "http://example.com:11434/path/v1"),
        ("http://example.com:11434", None, "http://example.com:11434/v1"),
        ("http://example.com:11434/", None, "http://example.com:11434/v1"),
        ("[::1]:11434", None, "http://[::1]:11434/v1"),
        ("https://gpu-box:11434", None, "https://gpu-box:11434/v1"),
    ],
)
def test_trim_warning_points_at_the_host_the_client_resolved(
    backend, caplog, monkeypatch, base_url, env_host, expected
):
    """The suggested URL is the one the `ollama` client resolved, not the raw `base_url`."""
    import logging

    if env_host is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", env_host)
    # Constructing the real backend would hit the server check; building the client
    # does not connect, so swap in a client resolved from the same inputs.
    backend._client = ollama.Client(base_url)
    tools = _booking_tools()
    with caplog.at_level(logging.WARNING):
        backend._warn_if_tool_schema_is_trimmed({"book": tools["book"]})

    (msg,) = _trim_warnings(caplog)
    assert f"base_url='{expected}'" in msg


async def test_chat_generation_warns_when_tool_schema_is_trimmed(backend, caplog):
    """`generate_from_chat_context` logs the trim warning for a tool the client trims."""
    import logging
    from unittest.mock import PropertyMock

    from mellea.stdlib.components import Message

    tools = _booking_tools()
    mock_async = MagicMock()
    mock_async.chat = MagicMock(return_value=MagicMock())
    with (
        patch.object(
            type(backend),
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_async,
        ),
        caplog.at_level(logging.WARNING),
    ):
        await backend.generate_from_chat_context(
            Message("user", "Book a room for Ada."),
            SimpleContext(),
            model_options={ModelOption.TOOLS: [tools["book"]]},
            tool_calls=True,
        )

    (msg,) = _trim_warnings(caplog)
    assert "Tool 'book'" in msg


# --- _to_ollama_tool_calls ---


def _openai_tool_call(name: str, arguments) -> dict:
    """Build an OpenAI-shaped assistant tool call with the given raw arguments."""
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_to_ollama_tool_calls_parses_json_string_arguments():
    """A valid JSON-string `arguments` is parsed back into a dict."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    result = _to_ollama_tool_calls(
        [_openai_tool_call("fn", '{"city": "Paris", "days": 3}')]
    )
    assert result == [
        {"function": {"name": "fn", "arguments": {"city": "Paris", "days": 3}}}
    ]


def test_to_ollama_tool_calls_passes_dict_arguments_through():
    """A dict `arguments` is carried through unchanged (no re-serialization)."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    args = {"already": "a dict"}
    result = _to_ollama_tool_calls([_openai_tool_call("fn", args)])
    assert result == [{"function": {"name": "fn", "arguments": args}}]


def test_to_ollama_tool_calls_empty_string_is_no_arg_call():
    """An empty-string `arguments` is a valid no-argument call translating to {}."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    result = _to_ollama_tool_calls([_openai_tool_call("fn", "")])
    assert result == [{"function": {"name": "fn", "arguments": {}}}]


def test_to_ollama_tool_calls_missing_arguments_key_is_no_arg_call():
    """A tool call with no `arguments` key defaults to a no-argument call."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    result = _to_ollama_tool_calls([{"function": {"name": "fn"}}])
    assert result == [{"function": {"name": "fn", "arguments": {}}}]


def test_to_ollama_tool_calls_missing_function_key_yields_none_name():
    """A tool call with no `function` key yields a null name and empty args."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    result = _to_ollama_tool_calls([{"id": "call_1", "type": "function"}])
    assert result == [{"function": {"name": None, "arguments": {}}}]


def test_to_ollama_tool_calls_invalid_json_is_dropped(caplog):
    """Unparsable JSON-string arguments are dropped (not defaulted to {}) and logged."""
    import logging

    from mellea.backends.ollama import _to_ollama_tool_calls

    with caplog.at_level(logging.WARNING):
        result = _to_ollama_tool_calls([_openai_tool_call("fn", "{not valid json")])

    # The misread call must NOT be replayed with default empty arguments.
    assert result == []
    assert any(
        "fn" in rec.message and "not valid JSON" in rec.message
        for rec in caplog.records
    ), "a warning naming the dropped tool call should be logged"


def test_to_ollama_tool_calls_non_object_json_is_dropped(caplog):
    """Valid JSON that is not an object (a bare list/scalar) is dropped and logged."""
    import logging

    from mellea.backends.ollama import _to_ollama_tool_calls

    with caplog.at_level(logging.WARNING):
        result = _to_ollama_tool_calls([_openai_tool_call("fn", "[1, 2, 3]")])

    assert result == []
    assert any("fn" in rec.message for rec in caplog.records)


def test_to_ollama_tool_calls_unsupported_type_is_dropped(caplog):
    """Arguments that are neither a string nor a dict are dropped and logged."""
    import logging

    from mellea.backends.ollama import _to_ollama_tool_calls

    with caplog.at_level(logging.WARNING):
        result = _to_ollama_tool_calls([_openai_tool_call("fn", 42)])

    assert result == []
    assert any("fn" in rec.message for rec in caplog.records)


def test_to_ollama_tool_calls_bad_call_does_not_drop_siblings(caplog):
    """One malformed call is dropped without discarding the valid calls around it."""
    import logging

    from mellea.backends.ollama import _to_ollama_tool_calls

    with caplog.at_level(logging.WARNING):
        result = _to_ollama_tool_calls(
            [
                _openai_tool_call("good_before", '{"a": 1}'),
                _openai_tool_call("bad", "{broken"),
                _openai_tool_call("good_after", '{"b": 2}'),
            ]
        )

    assert result == [
        {"function": {"name": "good_before", "arguments": {"a": 1}}},
        {"function": {"name": "good_after", "arguments": {"b": 2}}},
    ]


def test_to_ollama_tool_calls_empty_list():
    """An empty input list yields an empty output list."""
    from mellea.backends.ollama import _to_ollama_tool_calls

    assert _to_ollama_tool_calls([]) == []


# --- _simplify_and_merge ---


def test_simplify_and_merge_none_returns_empty_dict(backend):
    result = backend._simplify_and_merge(None)
    assert result == {}


def test_simplify_and_merge_all_to_mellea_entries(backend):
    """Every to_mellea entry remaps to its ModelOption via _simplify_and_merge."""
    for backend_key, mellea_key in backend.to_mellea_model_opts_map.items():
        # STOP_SEQUENCES is validated as list[str]; other sentinels accept anything.
        value = ["STOP"] if mellea_key == ModelOption.STOP_SEQUENCES else 42
        result = backend._simplify_and_merge({backend_key: value})
        assert mellea_key in result, f"{backend_key!r} did not produce {mellea_key!r}"
        assert result[mellea_key] == value


def test_simplify_and_merge_remaps_num_predict(backend):
    """Hardcoded anchor: the most critical mapping for generation length."""
    result = backend._simplify_and_merge({"num_predict": 128})
    assert ModelOption.MAX_NEW_TOKENS in result
    assert result[ModelOption.MAX_NEW_TOKENS] == 128


def test_simplify_and_merge_per_call_overrides_backend(mock_ollama_backend):
    # Backend sets num_predict=128; per-call value of 256 must win.
    b = mock_ollama_backend(
        model_id="granite3.3:8b", model_options={"num_predict": 128}
    )
    result = b._simplify_and_merge({"num_predict": 256})
    assert result[ModelOption.MAX_NEW_TOKENS] == 256


def test_simplify_and_merge_construction_thinking_false_persists(mock_ollama_backend):
    """Construction-time THINKING=False survives into the merged options (#1552).

    This is the exact path start_session(model_options={ModelOption.THINKING: False})
    relies on to suppress thinking across every call in a session.
    """
    b = mock_ollama_backend(
        model_id="granite3.3:8b", model_options={ModelOption.THINKING: False}
    )
    result = b._simplify_and_merge(None)
    assert result[ModelOption.THINKING] is False


def test_simplify_and_merge_per_call_thinking_overrides_construction(
    mock_ollama_backend,
):
    """A per-call THINKING value wins over the construction-time default (#1552)."""
    b = mock_ollama_backend(
        model_id="granite3.3:8b", model_options={ModelOption.THINKING: False}
    )
    result = b._simplify_and_merge({ModelOption.THINKING: True})
    assert result[ModelOption.THINKING] is True


def test_simplify_and_merge_construction_thinking_survives_unrelated_per_call_opts(
    mock_ollama_backend,
):
    """Construction-time THINKING=False is untouched by unrelated per-call opts (#1552)."""
    b = mock_ollama_backend(
        model_id="granite3.3:8b", model_options={ModelOption.THINKING: False}
    )
    result = b._simplify_and_merge({"num_predict": 256})
    assert result[ModelOption.THINKING] is False
    assert result[ModelOption.MAX_NEW_TOKENS] == 256


# --- _make_backend_specific_and_remove ---


def test_make_backend_specific_all_from_mellea_entries(backend):
    """Every from_mellea entry remaps to its backend key via _make_backend_specific_and_remove."""
    for mellea_key, backend_key in backend.from_mellea_model_opts_map.items():
        result = backend._make_backend_specific_and_remove({mellea_key: 42})
        assert backend_key in result, f"{mellea_key!r} did not produce {backend_key!r}"
        assert result[backend_key] == 42


def test_make_backend_specific_remaps_max_new_tokens(backend):
    """Hardcoded anchor: the most critical mapping for generation length."""
    opts = {ModelOption.MAX_NEW_TOKENS: 64}
    result = backend._make_backend_specific_and_remove(opts)
    assert "num_predict" in result
    assert result["num_predict"] == 64


def test_make_backend_specific_removes_sentinel_keys(backend):
    opts = {ModelOption.MAX_NEW_TOKENS: 32, ModelOption.SYSTEM_PROMPT: "sys"}
    result = backend._make_backend_specific_and_remove(opts)
    # Sentinel keys not in from_mellea_model_opts_map should be removed
    assert ModelOption.SYSTEM_PROMPT not in result


def test_ollama_stop_sequences_round_trip(backend):
    """Native `stop` -> sentinel -> `stop` round trip."""
    stops = ["END", "\n\nUser:"]

    simplified = backend._simplify_and_merge({"stop": stops})
    assert simplified[ModelOption.STOP_SEQUENCES] == stops

    backend_specific = backend._make_backend_specific_and_remove(
        {ModelOption.STOP_SEQUENCES: stops}
    )
    assert backend_specific["stop"] == stops
    assert ModelOption.STOP_SEQUENCES not in backend_specific


# --- chat_response_delta_merge ---


def _make_delta(
    content: str,
    role: str = "assistant",
    done: bool = False,
    thinking: str | None = None,
) -> ollama.ChatResponse:
    msg = ollama.Message(role=role, content=content, thinking=thinking)
    return ollama.ChatResponse(model="test", created_at=None, message=msg, done=done)


def test_delta_merge_first_sets_chat_response():
    mot = ModelOutputThunk(value=None)
    delta = _make_delta("Hello")
    chat_response_delta_merge(mot, delta)
    assert mot.raw.response is delta


def test_delta_merge_second_appends_content():
    mot = ModelOutputThunk(value=None)
    chat_response_delta_merge(mot, _make_delta("Hello"))
    chat_response_delta_merge(mot, _make_delta(" world"))
    assert mot.raw.response.message.content == "Hello world"


def test_delta_merge_done_propagated():
    mot = ModelOutputThunk(value=None)
    chat_response_delta_merge(mot, _make_delta("partial", done=False))
    chat_response_delta_merge(mot, _make_delta("", done=True))
    assert mot.raw.response.done is True


def test_delta_merge_role_set_from_first_delta():
    mot = ModelOutputThunk(value=None)
    chat_response_delta_merge(mot, _make_delta("hi", role="assistant"))
    chat_response_delta_merge(mot, _make_delta(" there", role=""))
    assert mot.raw.response.message.role == "assistant"


def test_delta_merge_thinking_concatenated():
    mot = ModelOutputThunk(value=None)
    chat_response_delta_merge(mot, _make_delta("reply", thinking="step 1"))
    chat_response_delta_merge(mot, _make_delta("", thinking=" step 2"))
    assert mot.raw.response.message.thinking == "step 1 step 2"


@pytest.mark.asyncio
async def test_processing_initializes_and_accumulates_thinking(
    backend: OllamaModelBackend,
):
    """processing() initializes thinking and accumulates chunk thinking text."""
    mot = ModelOutputThunk(value=None)
    await backend.processing(mot, _make_delta("answer", thinking="step 1"), {})

    assert mot.thinking == "step 1"
    assert mot._underlying_value == "answer"


# --- timeout wiring ---


def test_timeout_default_forwarded_to_clients():
    """When timeout is omitted, the 300 s default must be forwarded to both Ollama clients."""
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        patch("mellea.backends.ollama.ollama.Client") as mock_client,
        patch("mellea.backends.ollama.ollama.AsyncClient") as mock_async_client,
    ):
        OllamaModelBackend(model_id="granite3.3:8b")

    _, sync_kwargs = mock_client.call_args
    assert sync_kwargs.get("timeout") == 300.0
    _, async_kwargs = mock_async_client.call_args
    assert async_kwargs.get("timeout") == 300.0


def test_timeout_none_not_forwarded_to_clients():
    """Explicit timeout=None must omit the key — preserves the upstream SDK default (no timeout)."""
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        patch("mellea.backends.ollama.ollama.Client") as mock_client,
        patch("mellea.backends.ollama.ollama.AsyncClient") as mock_async_client,
    ):
        OllamaModelBackend(model_id="granite3.3:8b", timeout=None)

    _, sync_kwargs = mock_client.call_args
    assert "timeout" not in sync_kwargs
    _, async_kwargs = mock_async_client.call_args
    assert "timeout" not in async_kwargs


def test_timeout_forwarded_to_sync_and_async_clients():
    """When timeout is set, it must reach both ollama.Client and ollama.AsyncClient."""
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        patch("mellea.backends.ollama.ollama.Client") as mock_client,
        patch("mellea.backends.ollama.ollama.AsyncClient") as mock_async_client,
    ):
        OllamaModelBackend(model_id="granite3.3:8b", timeout=12.5)

    _, sync_kwargs = mock_client.call_args
    assert sync_kwargs.get("timeout") == 12.5
    _, async_kwargs = mock_async_client.call_args
    assert async_kwargs.get("timeout") == 12.5


def test_timeout_forwarded_to_new_async_clients_per_event_loop(mock_ollama_backend):
    """Newly created AsyncClients (one per event loop) must inherit the timeout."""
    backend = mock_ollama_backend(model_id="granite3.3:8b", timeout=7.0)
    with patch(
        "mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()
    ) as mock_async_client:
        backend._client_cache = type(backend._client_cache)(2)  # reset cache
        _ = backend._async_client

    _, async_kwargs = mock_async_client.call_args
    assert async_kwargs.get("timeout") == 7.0


# --- generate_from_raw empty-response handling (#599) ---


async def test_generate_from_raw_empty_response_soft_fails(mock_ollama_backend) -> None:
    """Empty done Ollama response soft-fails instead of raising.

    The result list must have the same length as the input actions so that
    sibling results from the same gather call are not discarded. The failing
    slot must have value="" and carry the RuntimeError on `mot.error`.
    """
    backend = mock_ollama_backend()
    empty = ollama.GenerateResponse(response="", done=True)

    with (
        patch("mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()),
        patch(
            "mellea.backends.ollama.asyncio.gather", new=AsyncMock(return_value=[empty])
        ),
    ):
        results = await backend.generate_from_raw(
            actions=[CBlock("What is 1+1?")], ctx=SimpleContext()
        )

    assert len(results) == 1, (
        "result list must match action count even on empty response"
    )
    assert results[0].value == "", "empty-response slot should have value=''"
    err = results[0].error
    assert isinstance(err, RuntimeError), (
        f"expected RuntimeError on mot.error, got {err!r}"
    )
    assert "599" in str(err), "error message should reference issue #599"
    assert "16326" in str(err), "error message should reference upstream Ollama issue"
    assert results[0].cancelled is False, (
        "soft-fail must not flip the cancelled flag — it is a sibling channel"
    )


async def test_generate_from_raw_thinking_response_not_flagged(
    mock_ollama_backend,
) -> None:
    """A thinking-model response with response="" and non-empty thinking is not an error.

    Thinking models legitimately return an empty response string alongside a non-empty
    thinking field — this must not be treated as an empty-response soft-fail.
    """
    backend = mock_ollama_backend()
    thinking_response = ollama.GenerateResponse(
        response="", thinking="Let me work this out...", done=True
    )

    with (
        patch("mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()),
        patch(
            "mellea.backends.ollama.asyncio.gather",
            new=AsyncMock(return_value=[thinking_response]),
        ),
    ):
        results = await backend.generate_from_raw(
            actions=[CBlock("What is 1+1?")], ctx=SimpleContext()
        )

    assert len(results) == 1
    assert results[0].error is None, (
        "thinking-only response should not be flagged as a model-load race"
    )


async def test_generate_from_raw_preserves_sibling_results_on_empty(
    mock_ollama_backend,
) -> None:
    """One empty response in a batch of three does not discard the other two results."""
    backend = mock_ollama_backend()
    good = ollama.GenerateResponse(
        response="2", done=True, eval_count=1, prompt_eval_count=5
    )
    empty = ollama.GenerateResponse(response="", done=True)

    with (
        patch("mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()),
        patch(
            "mellea.backends.ollama.asyncio.gather",
            new=AsyncMock(return_value=[good, empty, good]),
        ),
    ):
        results = await backend.generate_from_raw(
            actions=[CBlock("q1"), CBlock("q2"), CBlock("q3")], ctx=SimpleContext()
        )

    assert len(results) == 3, "all three slots should be returned"
    assert results[0].value == "2"
    assert results[0].error is None
    assert results[1].value == ""
    assert results[1].error is not None
    assert results[2].value == "2"
    assert results[2].error is None


# --- is_model_available casing ---


def test_is_model_available_matches_differently_cased_local_tag(mock_ollama_backend):
    """A caller-supplied name matches a locally-registered tag regardless of casing."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="granite4.1:3B")]
    )

    assert backend.is_model_available("granite4.1:3b") is True


def test_is_model_available_matches_when_query_is_uppercase(mock_ollama_backend):
    """The comparison is symmetric: an uppercase query matches a lowercase local tag."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="granite4.1:3b")]
    )

    assert backend.is_model_available("granite4.1:3B") is True


def test_is_model_available_false_when_no_match(mock_ollama_backend):
    """An unrelated local tag still returns False."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="llama3:8b")]
    )

    assert backend.is_model_available("granite4.1:3b") is False


# --- is_model_available exact-tag matching ---


def test_is_model_available_false_for_partial_tag_match(mock_ollama_backend):
    """A same-prefix, different-variant tag does not count as a match.

    "granite4.1:3b" and "granite4.1:3b-instruct-q4" are different tags; the
    installed variant is not the one that was asked for.
    """
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="granite4.1:3b-instruct-q4")]
    )

    assert backend.is_model_available("granite4.1:3b") is False


def test_is_model_available_defaults_untagged_query_to_latest(mock_ollama_backend):
    """An untagged query resolves to ":latest", matching Ollama's own default."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="granite4.1:latest")]
    )

    assert backend.is_model_available("granite4.1") is True


def test_is_model_available_untagged_query_does_not_match_other_tags(
    mock_ollama_backend,
):
    """An untagged query only resolves to ":latest", not any other installed tag."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[ollama.ListResponse.Model(model="granite4.1:3b")]
    )

    assert backend.is_model_available("granite4.1") is False


def test_is_model_available_skips_malformed_entry_instead_of_aborting(
    mock_ollama_backend,
):
    """An entry with no model name doesn't stop the scan of the remaining entries."""
    backend = mock_ollama_backend()
    backend._client.list.return_value = ollama.ListResponse(
        models=[
            ollama.ListResponse.Model(model=None),
            ollama.ListResponse.Model(model="granite4.1:3b"),
        ]
    )

    assert backend.is_model_available("granite4.1:3b") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Unit tests for Ollama backend pure-logic helpers — no Ollama server required.

Covers _simplify_and_merge, _make_backend_specific_and_remove,
chat_response_delta_merge, _strip_data_uri_prefix, and generate_from_raw exception propagation.
"""
