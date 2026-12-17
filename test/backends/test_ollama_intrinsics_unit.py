# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Ollama backend intrinsic generation path. No server required.

Mocks the Ollama async client to verify that `_generate_from_intrinsic` correctly:
- appends the io.yaml instruction (the adapter's activation text) as the last message
- passes the io.yaml response schema as `format` and requests logprobs
- routes the call to the Ollama model tag registered for the adapter function
- applies the `IntrinsicsResultProcessor` to the raw response
- user-provided model options override io.yaml parameter defaults
- raises when no adapter is registered, no model tag is configured for it, or
  streaming is requested
"""

import json
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import ollama
import pytest

from mellea.backends import ModelOption
from mellea.backends.adapters import (
    Adapter,
    AdapterType,
    Identity,
    ServerMediatedBinding,
    get_io_contract,
)
from mellea.backends.adapters._core import PromptBinding
from mellea.backends.ollama import OllamaModelBackend, _to_chat_completion_dict
from mellea.core import ModelOutputThunk
from mellea.formatters.granite.intrinsics import AdapterNotFoundError
from mellea.stdlib import functional as mfuncs
from mellea.stdlib.components import Intrinsic, Message
from mellea.stdlib.context import ChatContext
from mellea.stdlib.requirements import ALoraRequirement, LLMaJRequirement, Requirement

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

_SCORE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "string", "enum": [str(i) for i in range(10)]}},
    "required": ["score"],
    "additionalProperties": False,
}

# Minimal config: no transformations, no logprobs.  Good enough for tests that
# only inspect the API call.
_SIMPLE_CONFIG = {
    "model": None,
    "response_format": _SCORE_SCHEMA,
    "transformations": None,
    "instruction": "<certainty>",
    "parameters": {"max_completion_tokens": 64, "temperature": 1.0},
    "sentence_boundaries": None,
}

# Mirrors the real uncertainty io.yaml: likelihood + project transformations.
_UNCERTAINTY_CONFIG = {
    "model": None,
    "response_format": _SCORE_SCHEMA,
    "transformations": [
        {
            "type": "likelihood",
            "categories_to_values": {str(i): 0.1 * i + 0.05 for i in range(10)},
            "input_path": ["score"],
        },
        {
            "type": "project",
            "input_path": [],
            "retained_fields": {"score": "certainty"},
        },
    ],
    "instruction": "<certainty>",
    "parameters": {"max_completion_tokens": 15, "temperature": 0.0},
    "sentence_boundaries": None,
}

_ADAPTER_TAG = "mellea-test/uncertainty-alora:latest"

# ---------------------------------------------------------------------------
# Canned responses
# ---------------------------------------------------------------------------


def _simple_chat_response(content: str = '{"score": "9"}') -> ollama.ChatResponse:
    """Build a minimal ChatResponse with no logprobs."""
    return ollama.ChatResponse.model_validate(
        {
            "model": _ADAPTER_TAG,
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": "stop",
        }
    )


def _uncertainty_chat_response() -> ollama.ChatResponse:
    """Build a ChatResponse that the uncertainty result processor can parse.

    The likelihood transformation reads top_logprobs to compute an expected value.
    """
    return ollama.ChatResponse.model_validate(
        {
            "model": _ADAPTER_TAG,
            "message": {"role": "assistant", "content": '{"score": "9"}'},
            "done": True,
            "done_reason": "stop",
            "logprobs": [
                {
                    "token": '{"',
                    "logprob": 0.0,
                    "top_logprobs": [{"token": '{"', "logprob": 0.0}],
                },
                {
                    "token": "score",
                    "logprob": 0.0,
                    "top_logprobs": [{"token": "score", "logprob": 0.0}],
                },
                {
                    "token": '":',
                    "logprob": 0.0,
                    "top_logprobs": [{"token": '":', "logprob": 0.0}],
                },
                {
                    "token": ' "',
                    "logprob": 0.0,
                    "top_logprobs": [{"token": ' "', "logprob": 0.0}],
                },
                {
                    "token": "9",
                    "logprob": -0.05,
                    "top_logprobs": [
                        {"token": "9", "logprob": -0.05},
                        {"token": "4", "logprob": -3.0},
                    ],
                },
                {
                    "token": '"}',
                    "logprob": 0.0,
                    "top_logprobs": [{"token": '"}', "logprob": 0.0}],
                },
            ],
        }
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_backend(
    *, model_options: dict | None = None, adapter_models: dict | None = None
) -> OllamaModelBackend:
    """Return an OllamaModelBackend with all network calls patched out."""
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        patch("mellea.backends.ollama.ollama.Client", return_value=MagicMock()),
        patch("mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()),
    ):
        return OllamaModelBackend(
            model_id="granite4.1:3b",
            model_options=model_options,
            adapter_models=adapter_models,
        )


def _make_backend_with_adapter(
    config: dict,
    *,
    model_options: dict | None = None,
    adapter_models: dict | None = None,
) -> OllamaModelBackend:
    """Return an OllamaModelBackend with a registered uncertainty adapter.

    Defaults `adapter_models` to a tag for "uncertainty" so tests that don't
    care about model-tag routing aren't affected by it: generating against an
    adapter with no configured tag now raises (it would otherwise silently
    run against the plain base model with none of the adapter's weights).
    Pass `adapter_models={}` explicitly to opt into that unconfigured case.
    """
    if adapter_models is None:
        adapter_models = {"uncertainty": _ADAPTER_TAG}
    backend = _make_backend(model_options=model_options, adapter_models=adapter_models)
    adapter = Adapter(
        identity=Identity(name="uncertainty", adapter_type="alora"),
        io_contract=get_io_contract("uncertainty"),
        weights=ServerMediatedBinding(),
    )
    backend.add_adapter(adapter, config=config)
    return backend


def _make_context() -> ChatContext:
    """Return a simple two-turn chat context."""
    return (
        ChatContext()
        .add(Message("user", "What is the square root of 4?"))
        .add(Message("assistant", "The square root of 4 is 2."))
    )


async def _run_intrinsic(
    backend: OllamaModelBackend, response: ollama.ChatResponse, **kwargs
):
    """Run the uncertainty intrinsic against a mocked client; return (mot, mock_chat)."""
    mock_chat = AsyncMock(return_value=response)
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("uncertainty"), _make_context(), backend, strategy=None, **kwargs
        )
        await mot.avalue()
    return mot, mock_chat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_documents_folded_into_message_when_not_docs_as_message():
    """Documents extra_body has no Ollama transport, so they must land in a message.

    `_SIMPLE_CONFIG` sets no `docs_as_message`, mirroring the shipped
    answerability/citations/etc. io.yaml configs. Without folding, Ollama
    receives zero documents and still returns a schema-valid, meaningless score.
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    context = ChatContext().add(
        Message("user", "What is the square root of 4?", documents=["4 is 2 squared."])
    )
    mock_chat = AsyncMock(return_value=_simple_chat_response())
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("uncertainty"), context, backend, strategy=None
        )
        await mot.avalue()

    messages = mock_chat.call_args.kwargs["messages"]
    assert any("4 is 2 squared." in m["content"] for m in messages)
    # A tag's Granite chat template renders documents as `document <id>` roles.
    assert any(m["role"].startswith("document ") for m in messages)


async def test_instruction_appended_as_last_message():
    """The io.yaml instruction (the adapter activation text) is the final user message."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    _, mock_chat = await _run_intrinsic(backend, _simple_chat_response())

    mock_chat.assert_called_once()
    messages = mock_chat.call_args.kwargs["messages"]
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "<certainty>"
    assert messages[0]["content"] == "What is the square root of 4?"


async def test_format_and_logprobs_requested():
    """The io.yaml response schema is passed as `format`; likelihood rules request logprobs."""
    backend = _make_backend_with_adapter(_UNCERTAINTY_CONFIG)
    _, mock_chat = await _run_intrinsic(backend, _uncertainty_chat_response())

    call_kwargs = mock_chat.call_args.kwargs
    assert call_kwargs["format"] == _SCORE_SCHEMA
    assert call_kwargs["logprobs"] is True
    assert call_kwargs["top_logprobs"] == 10
    assert call_kwargs["stream"] is False


async def test_adapter_model_tag_used():
    """The call goes to the Ollama model registered for the adapter function."""
    backend = _make_backend_with_adapter(
        _SIMPLE_CONFIG, adapter_models={"uncertainty": _ADAPTER_TAG}
    )
    _, mock_chat = await _run_intrinsic(backend, _simple_chat_response())

    assert mock_chat.call_args.kwargs["model"] == _ADAPTER_TAG


async def test_generation_without_configured_tag_raises():
    """An adapter with no `adapter_models` entry raises rather than silently
    running against the plain base model.

    The rewriter still builds the adapter's activation prompt and enforces
    its response schema either way, so a silent fallback would return a
    schema-valid, meaningless answer from a model that never saw the
    adapter's weights — the same failure class already guarded against in
    `resolve_adapter()`.
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG, adapter_models={})

    with pytest.raises(ValueError, match="No Ollama model tag configured"):
        await _run_intrinsic(backend, _simple_chat_response())


async def test_alora_requirement_resolves_mapped_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A configured catalogue adapter is resolved before requirement routing."""
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: config_path,
    )
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    mock_chat = AsyncMock(return_value=_simple_chat_response())
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            ALoraRequirement("The response is correct."),
            _make_context(),
            backend,
            strategy=None,
        )
        await mot.avalue()

    assert mock_chat.call_args.kwargs["model"] == _ADAPTER_TAG
    assert backend.list_adapters() == ["requirement-check_alora"]


async def test_alora_requirement_runs_a_registered_lora():
    """An explicit `ALoraRequirement` runs whatever is registered under its name, not only an aLoRA."""
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    backend.add_adapter(
        Adapter(
            identity=Identity(name="requirement-check", adapter_type="lora"),
            io_contract=get_io_contract("requirement-check"),
            weights=ServerMediatedBinding(),
        ),
        config=_SIMPLE_CONFIG,
    )
    mock_chat = AsyncMock(return_value=_simple_chat_response())
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            ALoraRequirement("The response is correct."),
            _make_context(),
            backend,
            strategy=None,
        )
        await mot.avalue()

    assert mock_chat.call_args.kwargs["model"] == _ADAPTER_TAG
    assert backend.list_adapters() == ["requirement-check_lora"]


@pytest.mark.parametrize(
    ("adapter_type", "rerouted"), [("alora", True), ("lora", False)]
)
async def test_plain_requirement_reroutes_to_an_alora_but_not_a_lora(
    caplog, adapter_type, rerouted
):
    """A plain `Requirement` reroutes to a registered aLoRA; a LoRA falls back and warns."""
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    backend.add_adapter(
        Adapter(
            identity=Identity(name="requirement-check", adapter_type=adapter_type),
            io_contract=get_io_contract("requirement-check"),
            weights=ServerMediatedBinding(),
        ),
        config=_SIMPLE_CONFIG,
    )

    with (
        patch.object(
            OllamaModelBackend, "_generate_from_intrinsic", new_callable=AsyncMock
        ) as mock_intrinsic,
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        patch.object(OllamaModelBackend, "resolve_adapter") as mock_resolve,
        caplog.at_level("WARNING"),
    ):
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(
            Requirement("The response is correct."), _make_context(), model_options={}
        )

    assert mock_intrinsic.await_count == int(rerouted)
    assert mock_standard.await_count == int(not rerouted)
    assert caplog.text.count("registered as 'lora'") == int(not rerouted)
    # Already registered, so the gate doesn't cold-resolve it again.
    mock_resolve.assert_not_called()


@pytest.mark.parametrize("routing_off", ["llmaj_requirement", "default_off"])
async def test_requirement_that_never_reroutes_does_not_warn_about_a_lora(
    caplog, routing_off
):
    """No skipped-LoRA warning when the requirement would not reroute anyway."""
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    backend.default_to_constraint_checking_alora = routing_off != "default_off"
    backend.add_adapter(
        Adapter(
            identity=Identity(name="requirement-check", adapter_type="lora"),
            io_contract=get_io_contract("requirement-check"),
            weights=ServerMediatedBinding(),
        ),
        config=_SIMPLE_CONFIG,
    )
    action = (
        LLMaJRequirement("The response is correct.")
        if routing_off == "llmaj_requirement"
        else Requirement("The response is correct.")
    )

    with (
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        caplog.at_level("WARNING"),
    ):
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(action, _make_context(), model_options={})

    mock_standard.assert_awaited_once()
    assert "registered as 'lora'" not in caplog.text


async def test_requirement_that_is_both_alora_and_llmaj_uses_llmaj():
    """A requirement subclassing both `ALoraRequirement` and `LLMaJRequirement` is judged."""

    class _JudgedALoraRequirement(ALoraRequirement, LLMaJRequirement):
        pass

    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    backend.add_adapter(
        Adapter(
            identity=Identity(name="requirement-check", adapter_type="alora"),
            io_contract=get_io_contract("requirement-check"),
            weights=ServerMediatedBinding(),
        ),
        config=_SIMPLE_CONFIG,
    )

    with (
        patch.object(
            OllamaModelBackend, "_generate_from_intrinsic", new_callable=AsyncMock
        ) as mock_intrinsic,
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
    ):
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(
            _JudgedALoraRequirement("The response is correct.", "requirement-check"),
            _make_context(),
            model_options={},
        )

    mock_intrinsic.assert_not_awaited()
    mock_standard.assert_awaited_once()


@pytest.mark.parametrize("adapter_types", [(AdapterType.LORA,), (AdapterType.PROMPT,)])
def test_resolve_adapter_refuses_type_the_tag_does_not_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, adapter_types
):
    """The model tag fixes the adapter type, so a filter can only accept or refuse it.

    `requirement-check` is served as an aLoRA. With `PROMPT` allowed it falls
    back to the prompt, which isn't published here.
    """
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: config_path,
    )
    monkeypatch.setattr(
        "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
        MagicMock(side_effect=AdapterNotFoundError("no prompt")),
    )
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})

    with pytest.raises(ValueError, match=r"not available as .* serves it as 'alora'"):
        backend.resolve_adapter("requirement-check", adapter_types=adapter_types)
    assert backend.list_adapters() == []


def test_resolve_adapter_falls_back_to_prompt_when_tag_type_is_filtered_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    io_yaml = tmp_path / "io.yaml"
    io_yaml.write_text(json.dumps(_PROMPT_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
        MagicMock(return_value=(io_yaml, False)),
    )
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})

    adapter = backend.resolve_adapter(
        "requirement-check", adapter_types=(AdapterType.LORA, AdapterType.PROMPT)
    )

    assert isinstance(adapter.weights, PromptBinding)
    assert backend.list_adapters() == ["requirement-check_prompt"]


def test_resolve_adapter_accepts_type_the_tag_serves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: config_path,
    )
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})

    adapter = backend.resolve_adapter(
        "requirement-check", adapter_types=(AdapterType.LORA, AdapterType.ALORA)
    )
    assert adapter.identity.adapter_type == "alora"


def test_resolve_adapter_conflicting_filter_on_warm_hit_raises():
    """A filter that excludes what's registered raises; Ollama can't deregister."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)

    with pytest.raises(ValueError, match="cannot deregister adapters"):
        backend.resolve_adapter("uncertainty", adapter_types=(AdapterType.LORA,))
    assert backend.resolve_adapter("uncertainty").identity.adapter_type == "alora"


def test_add_adapter_refuses_second_adapter_for_a_capability():
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    lora = Adapter(
        identity=Identity(name="uncertainty", adapter_type="lora"),
        io_contract=get_io_contract("uncertainty"),
        weights=ServerMediatedBinding(),
    )

    with pytest.raises(ValueError, match="one adapter per capability"):
        backend.add_adapter(lora, config=_SIMPLE_CONFIG)
    assert backend.list_adapters() == ["uncertainty_alora"]


def test_add_adapter_same_key_duplicate_warns_and_keeps_original(caplog):
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    original = backend._added_adapters["uncertainty_alora"]
    duplicate = Adapter(
        identity=Identity(name="uncertainty", adapter_type="alora"),
        io_contract=get_io_contract("uncertainty"),
        weights=ServerMediatedBinding(),
    )

    with caplog.at_level("WARNING"):
        backend.add_adapter(duplicate, config=_SIMPLE_CONFIG)

    assert "already registered; refusing to overwrite it" in caplog.text
    assert backend._added_adapters["uncertainty_alora"] is original


async def test_llmaj_requirement_never_attempts_adapter_resolve():
    """LLMaJRequirement always falls back to LLM-as-judge, so it must never

    pay for a resolve_adapter() download that its result would just discard.
    """
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    action = LLMaJRequirement("The response is correct.")
    ctx = _make_context()

    with (
        patch.object(
            backend, "resolve_adapter", side_effect=AssertionError("should not resolve")
        ) as mock_resolve,
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
    ):
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(action, ctx, model_options={})

    mock_resolve.assert_not_called()
    mock_standard.assert_awaited_once()


async def test_requirement_reroute_falls_back_when_resolve_fails():
    """A resolve_adapter() failure during automatic rerouting must not fail the call."""
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    action = Requirement("Be polite.")
    ctx = _make_context()

    with (
        patch.object(
            backend, "resolve_adapter", side_effect=RuntimeError("network error")
        ),
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
    ):
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(action, ctx, model_options={})

    # Fell back to regular generation instead of propagating the failure.
    mock_standard.assert_awaited_once()


async def test_alora_requirement_raises_when_resolve_fails():
    """An explicit `ALoraRequirement` raises with the resolve error chained when the resolve fails.

    The same resolve failure a plain `Requirement` absorbs (see
    `test_requirement_reroute_falls_back_when_resolve_fails`) must surface for
    an explicit `ALoraRequirement`. The original exception is chained as `__cause__`
    so callers can inspect what went wrong.
    """
    backend = _make_backend(adapter_models={"requirement-check": _ADAPTER_TAG})
    action = ALoraRequirement("Be polite.")
    ctx = _make_context()

    with (
        patch.object(
            backend, "resolve_adapter", side_effect=RuntimeError("network error")
        ),
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        pytest.raises(ValueError, match="could not be resolved") as excinfo,
    ):
        await backend._generate_from_context(action, ctx, model_options={})

    mock_standard.assert_not_awaited()
    assert isinstance(excinfo.value.__cause__, RuntimeError)


async def test_alora_requirement_raises_when_adapter_never_registered():
    """With no adapter registered and nothing to resolve, an explicit
    `ALoraRequirement` raises; a plain `Requirement` still falls back.
    """
    backend = _make_backend()
    ctx = _make_context()

    with patch.object(
        OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
    ) as mock_standard:
        mock_standard.return_value = MagicMock()

        with pytest.raises(ValueError, match="no usable 'requirement-check' adapter"):
            await backend._generate_from_context(
                ALoraRequirement("Be polite."), ctx, model_options={}
            )
        mock_standard.assert_not_awaited()

        await backend._generate_from_context(
            Requirement("Be polite."), ctx, model_options={}
        )
        mock_standard.assert_awaited_once()


async def test_requirement_reroute_falls_back_when_warm_adapter_has_no_tag():
    """A plain `Requirement` falls back to LLMaJ when a warm-added adapter has no model tag.

    The adapter is already registered via add_adapter() (so the cold-resolve
    gate never runs), but no Ollama model tag is configured for it. Without
    this check, reroute_to_alora would stay True, _generate_from_intrinsic
    would hit its own ValueError for the missing tag, and that exception
    would propagate out of validate() instead of degrading like the
    not-yet-added case does.
    """
    backend = _make_backend(adapter_models={})
    backend.add_adapter(
        Adapter(
            identity=Identity(name="requirement-check", adapter_type="alora"),
            io_contract=get_io_contract("requirement-check"),
            weights=ServerMediatedBinding(),
        ),
        config=_SIMPLE_CONFIG,
    )
    action = Requirement("The response is correct.")
    ctx = _make_context()

    with patch.object(
        OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
    ) as mock_standard:
        mock_standard.return_value = MagicMock()
        await backend._generate_from_context(action, ctx, model_options={})

    mock_standard.assert_awaited_once()


async def test_alora_requirement_raises_when_warm_adapter_has_no_tag():
    """An explicit `ALoraRequirement` is not downgraded when the tag is missing.

    Same setup as the plain-`Requirement` test above: the adapter is
    registered but has no Ollama model tag. For an explicit
    `ALoraRequirement` that raises instead of falling back to LLMaJ.
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG, adapter_models={})
    action = ALoraRequirement("The response is correct.", "uncertainty")
    ctx = _make_context()

    with (
        patch.object(
            OllamaModelBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        pytest.raises(ValueError, match="no Ollama model tag"),
    ):
        await backend._generate_from_context(action, ctx, model_options={})

    mock_standard.assert_not_awaited()


async def test_plain_requirement_reroutes_to_a_registered_prompt_without_tag():
    """A registered prompt needs no `adapter_models` tag to serve `validate()`."""
    backend = _make_backend(adapter_models={})
    backend.add_adapter(
        _prompt_adapter("requirement-check"),
        config={**_PROMPT_CONFIG, "instruction": "Check: {requirement}"},
    )

    with patch.object(
        OllamaModelBackend, "_generate_from_intrinsic", new_callable=AsyncMock
    ) as mock_intrinsic:
        mock_intrinsic.return_value = MagicMock()
        await backend._generate_from_context(
            Requirement("The response is correct."), _make_context(), model_options={}
        )

    mock_intrinsic.assert_awaited_once()


async def test_result_processor_applied():
    """Full uncertainty config: likelihood + project transforms produce the expected JSON."""
    backend = _make_backend_with_adapter(_UNCERTAINTY_CONFIG)
    mot, _ = await _run_intrinsic(backend, _uncertainty_chat_response())

    parsed = json.loads(mot.value)
    assert list(parsed.keys()) == ["certainty"]
    score = parsed["certainty"]
    assert isinstance(score, float)
    # Expected value over {9: 0.95, 4: 0.45} weighted by exp(logprob); 9 dominates.
    assert 0.9 < score < 0.95


async def test_malformed_output_raises_documented_valueerror():
    """Non-JSON output re-raises as the ValueError the intrinsic docstrings document."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    with pytest.raises(ValueError, match="did not return a JSON"):
        await _run_intrinsic(backend, _simple_chat_response(content="not json"))


async def test_io_yaml_parameters_forwarded():
    """io.yaml max_completion_tokens and temperature reach Ollama's options."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    _, mock_chat = await _run_intrinsic(backend, _simple_chat_response())

    options = mock_chat.call_args.kwargs["options"]
    assert options["num_predict"] == 64
    assert options["temperature"] == 1.0


async def test_model_options_override_io_yaml_defaults():
    """User-provided temperature overrides the io.yaml default; other defaults remain."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    _, mock_chat = await _run_intrinsic(
        backend,
        _simple_chat_response(),
        model_options={ModelOption.TEMPERATURE: 0.5, ModelOption.SEED: 42},
    )

    options = mock_chat.call_args.kwargs["options"]
    assert options["temperature"] == 0.5
    assert options["seed"] == 42
    assert options["num_predict"] == 64


async def test_no_adapter_raises_valueerror():
    """Calling an intrinsic with no registered adapter raises ValueError."""
    backend = _make_backend()

    with pytest.raises(ValueError, match="has no adapter"):
        await mfuncs.aact(
            Intrinsic("uncertainty"), _make_context(), backend, strategy=None
        )


async def test_streaming_raises():
    """Intrinsics do not support streaming, so this raises NotImplementedError."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)

    with pytest.raises(NotImplementedError, match="do not support streaming"):
        await mfuncs.aact(
            Intrinsic("uncertainty"),
            _make_context(),
            backend,
            strategy=None,
            model_options={ModelOption.STREAM: True},
        )


async def test_tools_passed_to_api():
    """Tools are forwarded to the chat call when tool_calls=True."""
    from mellea.backends.tools import MelleaTool

    def get_temperature(location: str) -> int:
        """Returns the temperature of a city.

        Args:
            location: A city name.
        """
        return 21

    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    _, mock_chat = await _run_intrinsic(
        backend,
        _simple_chat_response(),
        tool_calls=True,
        model_options={ModelOption.TOOLS: [MelleaTool.from_callable(get_temperature)]},
    )

    tools = mock_chat.call_args.kwargs["tools"]
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "get_temperature"


# ---------------------------------------------------------------------------
# Adapter registration and response conversion
# ---------------------------------------------------------------------------


def test_add_adapter_registers_server_mediated_adapter():
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    assert backend.list_adapters() == ["uncertainty_alora"]


def test_add_adapter_rejects_other_adapter_types():
    backend = _make_backend()
    with pytest.raises(TypeError, match="ServerMediatedBinding"):
        backend.add_adapter(object())  # type: ignore[arg-type]


def test_add_adapter_requires_io_yaml_config():
    backend = _make_backend()
    adapter = Adapter(
        identity=Identity(name="uncertainty", adapter_type="alora"),
        io_contract=get_io_contract("uncertainty"),
        weights=ServerMediatedBinding(),
    )

    with pytest.raises(ValueError, match=r"No io\.yaml config"):
        backend.add_adapter(adapter)


def test_resolve_adapter_requires_configured_model_tag():
    """Without a tag or a published prompt, resolving raises and keeps the tag hint.

    Registering the adapter's io.yaml without a tag would make generation run
    the base `model_id` with none of the adapter's weights.
    """
    backend = _make_backend()

    with (
        patch(
            "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
            side_effect=AdapterNotFoundError("no prompt"),
        ),
        pytest.raises(ValueError, match=r"No Ollama model tag configured"),
    ):
        backend.resolve_adapter("uncertainty")
    assert backend.list_adapters() == []


def test_resolve_adapter_falls_back_to_lora_when_alora_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """citations/hallucination_detection/context-attribution ship LoRA only."""
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    backend = _make_backend(adapter_models={"citations": _ADAPTER_TAG})
    recorded_adapter_types: list[str] = []

    def _fake_obtain_io_yaml(*_args, adapter_type: str, **_kwargs) -> Path:
        recorded_adapter_types.append(adapter_type)
        return config_path

    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        _fake_obtain_io_yaml,
    )

    adapter = backend.resolve_adapter("citations")

    assert recorded_adapter_types == ["lora"]
    assert adapter.identity.adapter_type == "lora"


def test_resolve_adapter_registers_server_mediated_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Resolving a capability creates the modern adapter shape without a server call."""
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    backend = _make_backend(adapter_models={"uncertainty": _ADAPTER_TAG})
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: config_path,
    )

    adapter = backend.resolve_adapter("uncertainty")

    assert adapter.identity.name == "uncertainty"
    assert adapter.identity.adapter_type == "alora"
    assert isinstance(adapter.weights, ServerMediatedBinding)
    assert backend.list_adapters() == ["uncertainty_alora"]


def test_resolve_adapter_coalesces_concurrent_cold_resolves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Concurrent resolve_adapter() calls for the same name share one cold resolve.

    Without coalescing, each concurrent caller would independently
    re-download and re-parse the same `io.yaml`.
    """
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    backend = _make_backend(adapter_models={"uncertainty": _ADAPTER_TAG})

    call_count = 0
    in_flight = 0
    max_in_flight = 0
    counters_lock = threading.Lock()

    def _fake_obtain_io_yaml(*_args, **_kwargs) -> Path:
        nonlocal call_count, in_flight, max_in_flight
        with counters_lock:
            call_count += 1
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        time.sleep(0.05)  # give a second, uncoalesced caller a chance to overlap
        with counters_lock:
            in_flight -= 1
        return config_path

    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        _fake_obtain_io_yaml,
    )

    results: list = []
    errors: list[BaseException] = []

    def _resolve():
        try:
            results.append(backend.resolve_adapter("uncertainty"))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=_resolve) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors, errors
    # Coalesced onto a single cold resolve: only one download, and never two
    # threads inside the download body at the same time.
    assert call_count == 1
    assert max_in_flight == 1
    assert len(results) == 2
    assert results[0] is results[1]


def test_resolve_adapter_explains_missing_huggingface_extra(
    monkeypatch: pytest.MonkeyPatch,
):
    """The optional dependency failure names the extra users need to install."""
    backend = _make_backend(adapter_models={"uncertainty": _ADAPTER_TAG})
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ModuleNotFoundError(name="huggingface_hub")
        ),
    )

    with pytest.raises(ImportError, match=r"uv sync --extra switch"):
        backend.resolve_adapter("uncertainty")


def test_base_model_name_maps_ollama_tag_to_hf_name():
    backend = _make_backend()
    assert backend.base_model_name == "granite-4.1-3b"


def test_base_model_name_unknown_tag_unchanged():
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        patch("mellea.backends.ollama.ollama.Client", return_value=MagicMock()),
        patch("mellea.backends.ollama.ollama.AsyncClient", return_value=MagicMock()),
    ):
        backend = OllamaModelBackend(model_id="someone/custom:3b")
    assert backend.base_model_name == "someone/custom:3b"


def test_to_chat_completion_dict_with_logprobs():
    result = _to_chat_completion_dict(_uncertainty_chat_response())

    choice = result["choices"][0]
    assert choice["message"]["content"] == '{"score": "9"}'
    assert choice["finish_reason"] == "stop"
    digit = choice["logprobs"]["content"][4]
    assert digit["token"] == "9"
    assert digit["top_logprobs"][1] == {"token": "4", "logprob": -3.0}


def test_to_chat_completion_dict_without_logprobs():
    result = _to_chat_completion_dict(_simple_chat_response())

    assert result["choices"][0]["logprobs"] is None


# ---------------------------------------------------------------------------
# Prompt fallback
# ---------------------------------------------------------------------------

_PROMPT_CONFIG = {**_SIMPLE_CONFIG, "instruction": "Rate your certainty from 0 to 9."}


def _prompt_adapter(name: str = "uncertainty") -> Adapter:
    return Adapter(
        identity=Identity(name=name, adapter_type="prompt", capability=name),
        io_contract=get_io_contract(name),
        weights=PromptBinding(
            name=name,
            repo_id="ibm-granite/granitelib-core-r1.0",
            revision="abc123",
            target_model_name="granite-4.1-3b",
        ),
    )


def test_resolve_adapter_without_tag_falls_back_to_prompt(tmp_path: Path):
    io_yaml = tmp_path / "io.yaml"
    io_yaml.write_text(json.dumps(_PROMPT_CONFIG), encoding="utf-8")
    backend = _make_backend()

    with patch(
        "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
        return_value=(io_yaml, False),
    ) as resolve_prompt:
        adapter = backend.resolve_adapter("uncertainty")

    assert isinstance(adapter.weights, PromptBinding)
    assert adapter.weights.target_model_name == "granite-4.1-3b"
    assert resolve_prompt.call_args.args[1] == "granite-4.1-3b"
    assert backend.list_adapters() == ["uncertainty_prompt"]


def test_resolve_adapter_tag_wins_over_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    config_path = tmp_path / "io.yaml"
    config_path.write_text(json.dumps(_SIMPLE_CONFIG), encoding="utf-8")
    monkeypatch.setattr(
        "mellea.backends.ollama.granite_formatters.intrinsics.obtain_io_yaml",
        lambda *_args, **_kwargs: config_path,
    )
    backend = _make_backend(adapter_models={"uncertainty": _ADAPTER_TAG})

    with patch(
        "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml"
    ) as resolve_prompt:
        adapter = backend.resolve_adapter("uncertainty")

    assert isinstance(adapter.weights, ServerMediatedBinding)
    resolve_prompt.assert_not_called()


def test_resolve_adapter_without_tag_raises_if_fallback_registers_nothing():
    backend = _make_backend()

    with (
        patch("mellea.backends.ollama._register_available_composed_adapter"),
        pytest.raises(KeyError, match="not found after registration"),
    ):
        backend.resolve_adapter("uncertainty")


def test_resolve_adapter_without_tag_and_prompt_excluded_raises():
    backend = _make_backend()

    with (
        patch(
            "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml"
        ) as resolve_prompt,
        pytest.raises(ValueError, match=r"No Ollama model tag configured"),
    ):
        backend.resolve_adapter("uncertainty", adapter_types=(AdapterType.ALORA,))
    resolve_prompt.assert_not_called()


def test_add_adapter_accepts_prompt_binding_and_self_fetches():
    backend = _make_backend()
    with patch(
        "mellea.backends.ollama._obtain_prompt_io_yaml_config",
        return_value=dict(_PROMPT_CONFIG),
    ) as fetch:
        backend.add_adapter(_prompt_adapter())

    fetch.assert_called_once()
    assert backend.list_adapters() == ["uncertainty_prompt"]


def test_add_adapter_prompt_without_instruction_raises():
    backend = _make_backend()
    with pytest.raises(ValueError, match="no usable 'instruction'"):
        backend.add_adapter(
            _prompt_adapter(), config={**_PROMPT_CONFIG, "instruction": None}
        )
    assert backend.list_adapters() == []


async def test_prompt_generation_runs_the_base_model():
    backend = _make_backend(adapter_models={})
    backend.add_adapter(_prompt_adapter(), config=dict(_PROMPT_CONFIG))
    _, mock_chat = await _run_intrinsic(backend, _simple_chat_response())

    kwargs = mock_chat.call_args.kwargs
    assert kwargs["model"] == "granite4.1:3b"
    assert kwargs["messages"][-1]["content"] == _PROMPT_CONFIG["instruction"]


@pytest.mark.parametrize("with_docs", [True, False])
async def test_prompt_generation_sends_documents_in_a_user_message(with_docs):
    """A prompt runs on any model, so documents go in a user message, not roles."""
    backend = _make_backend(adapter_models={})
    backend.add_adapter(_prompt_adapter(), config=dict(_PROMPT_CONFIG))
    documents = ["4 is 2 squared."] if with_docs else None
    context = ChatContext().add(
        Message("user", "What is the square root of 4?", documents=documents)
    )
    mock_chat = AsyncMock(return_value=_simple_chat_response())
    mock_client = MagicMock()
    mock_client.chat = mock_chat
    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("uncertainty"), context, backend, strategy=None
        )
        await mot.avalue()

    messages = mock_chat.call_args.kwargs["messages"]
    assert not any(m["role"].startswith("document ") for m in messages)
    if with_docs:
        assert messages[0]["role"] == "user"
        assert "4 is 2 squared." in messages[0]["content"]
    else:
        assert messages[0]["content"] == "What is the square root of 4?"
