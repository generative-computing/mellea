# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OpenAI backend intrinsic generation path — no server required.

Mocks the OpenAI async client to verify that `_generate_from_intrinsic` correctly:
- injects `intrinsic_name` into `chat_template_kwargs`
- applies the `IntrinsicsResultProcessor` to the raw response
- forwards `temperature` and `seed` from model options
- user-provided model options override io.yaml parameter defaults
- all applicable model options (MAX_NEW_TOKENS, SYSTEM_PROMPT, etc.) are forwarded
- raises when no adapter is registered or streaming is requested
"""

import asyncio
import base64
import json
import logging
import math
import pathlib
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
import yaml
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
from openai.types.chat.chat_completion_token_logprob import (
    ChatCompletionTokenLogprob,
    TopLogprob,
)
from openai.types.completion_usage import CompletionUsage

from mellea.backends import ModelOption
from mellea.backends.adapters import AdapterType
from mellea.backends.adapters._core import (
    Adapter as _AdapterCore,
    Identity,
    PromptBinding,
)
from mellea.backends.adapters.adapter import (
    _embedded_adapter_from_entry,
    _NoEmbeddedAdaptersError,
)
from mellea.backends.adapters.io_contracts import get_io_contract
from mellea.backends.openai import OpenAIBackend
from mellea.core import ModelOutputThunk, Requirement
from mellea.plugins.types import HookType
from mellea.stdlib import functional as mfuncs
from mellea.stdlib.components import Document, Intrinsic, Message
from mellea.stdlib.components.intrinsic._util import call_intrinsic
from mellea.stdlib.context import ChatContext, SimpleContext
from mellea.stdlib.requirements import ALoraRequirement, LLMaJRequirement

_TEST_DIR = pathlib.Path(__file__).parent
_INTRINSICS_DATA = _TEST_DIR / "test_adapters" / "intrinsics-data"

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

# Minimal config: no transformations, no logprobs.  Good enough for most tests
# that only inspect the API call (chat_template_kwargs, temp/seed forwarding).
_SIMPLE_CONFIG = {
    "model": None,
    "response_format": None,
    "transformations": None,
    "instruction": None,
    "parameters": {"max_completion_tokens": 64},
    "sentence_boundaries": None,
}

# Config that sets temperature and seed in the io.yaml parameters, simulating
# an intrinsic whose io.yaml provides default sampling settings.
_CONFIG_WITH_TEMP_AND_SEED = {
    "model": None,
    "response_format": None,
    "transformations": None,
    "instruction": None,
    "parameters": {"max_completion_tokens": 64, "temperature": 1.0, "seed": 99},
    "sentence_boundaries": None,
}

# Config that sets reasoning_effort in io.yaml parameters (e.g. an intrinsic
# that defaults to low reasoning).
_CONFIG_WITH_REASONING_EFFORT = {
    "model": None,
    "response_format": None,
    "transformations": None,
    "instruction": None,
    "parameters": {"max_completion_tokens": 64, "reasoning_effort": "low"},
    "sentence_boundaries": None,
}

# Full answerability config with likelihood + nest transformations.
_ANSWERABILITY_CONFIG = yaml.safe_load(
    (_INTRINSICS_DATA / "answerability.yaml").read_text()
)

# ---------------------------------------------------------------------------
# Canned responses
# ---------------------------------------------------------------------------


def _simple_chat_completion(content: str = '{"result": "ok"}') -> ChatCompletion:
    """Build a minimal ChatCompletion with no logprobs."""
    return ChatCompletion(
        id="test-simple",
        created=0,
        model="granite-switch",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=4, total_tokens=14),
    )


def _answerability_chat_completion() -> ChatCompletion:
    """Build a ChatCompletion that the answerability result processor can parse.

    The likelihood transformation reads top_logprobs to compute an expected value.
    """
    return ChatCompletion(
        id="test-ans",
        created=0,
        model="granite-switch",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content='"answerable"'),
                logprobs=ChoiceLogprobs(
                    content=[
                        ChatCompletionTokenLogprob(
                            token='"',
                            logprob=-0.01,
                            top_logprobs=[TopLogprob(token='"', logprob=-0.01)],
                            bytes=None,
                        ),
                        ChatCompletionTokenLogprob(
                            token="answerable",
                            logprob=-0.05,
                            top_logprobs=[
                                TopLogprob(token="answerable", logprob=-0.05),
                                TopLogprob(token="unanswerable", logprob=-5.0),
                            ],
                            bytes=None,
                        ),
                        ChatCompletionTokenLogprob(
                            token='"',
                            logprob=-0.001,
                            top_logprobs=[TopLogprob(token='"', logprob=-0.001)],
                            bytes=None,
                        ),
                    ]
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_backend_with_adapter(
    config: dict, *, model_options: dict | None = None
) -> OpenAIBackend:
    """Return an OpenAIBackend with a registered embedded answerability adapter."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
        model_options=model_options,
    )
    adapter = _embedded_adapter_from_entry(
        intrinsic_name="answerability", technology="alora"
    )
    backend.add_adapter(adapter, config=config)
    return backend


def _make_context() -> ChatContext:
    """Return a simple two-turn chat context."""
    return ChatContext().add(Message("user", "What is the square root of 4?"))


def _make_backend_with_composed_adapter(config: dict) -> OpenAIBackend:
    """Return an OpenAIBackend with a composed `Adapter` built by hand.

    Builds the composed `Adapter` directly (rather than through
    `_embedded_adapter_from_entry`, as `_make_backend_with_adapter` does) so
    the hand-constructed identity/io_contract/weights path is exercised too
    (Epic #929, issue #1144).
    """
    from mellea.backends.adapters._core import (
        Adapter as _AdapterCore,
        EmbeddedBinding,
        Identity,
    )
    from mellea.backends.adapters.io_contracts import get_io_contract

    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    adapter = _AdapterCore(
        identity=Identity(
            name="answerability", adapter_type="alora", capability="answerability"
        ),
        io_contract=get_io_contract("answerability"),
        weights=EmbeddedBinding(),
    )
    backend.add_adapter(adapter, config=config)
    return backend


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_chat_template_kwargs_set():
    """_generate_from_intrinsic injects intrinsic_name into chat_template_kwargs."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    mock_create.assert_called_once()
    call_kwargs = mock_create.call_args
    extra_body = call_kwargs.kwargs.get("extra_body", {})

    assert "chat_template_kwargs" in extra_body
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"
    # No documents in the context means no mirror: an empty documents list is
    # falsy in the chat template too, so mirroring it would change nothing.
    assert "documents" not in extra_body["chat_template_kwargs"]
    # No io.yaml response_format means no schema to send.
    assert "response_format" not in call_kwargs.kwargs


async def test_composed_adapter_drives_generate_from_intrinsic():
    """A hand-constructed composed `Adapter` drives the full generation
    path — activation, name/config resolution (Epic #929, issue #1144)."""
    backend = _make_backend_with_composed_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    mock_create.assert_called_once()
    call_kwargs = mock_create.call_args
    extra_body = call_kwargs.kwargs.get("extra_body", {})

    assert "chat_template_kwargs" in extra_body
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"


async def test_construction_time_extra_body_default_survives_intrinsic_call():
    """A construction-time extra_body default must survive an intrinsic call
    that supplies its own unrelated per-call extra_body, alongside the
    adapter's own chat_template_kwargs.adapter_name write."""
    backend = _make_backend_with_adapter(
        _SIMPLE_CONFIG,
        model_options={
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        },
    )
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={"extra_body": {"some_unrelated_field": 123}},
        )
        await mot.avalue()

    mock_create.assert_called_once()
    extra_body = mock_create.call_args.kwargs.get("extra_body", {})

    assert extra_body["some_unrelated_field"] == 123
    assert extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"


async def test_result_processor_applied():
    """Full answerability config: likelihood + nest transforms produce the expected JSON."""
    backend = _make_backend_with_adapter(_ANSWERABILITY_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_answerability_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    # The result processor should have applied likelihood (logprobs → float)
    # and nest (wrap in {"answerability_likelihood": <float>}).
    parsed = json.loads(mot.value)
    assert "answerability_likelihood" in parsed
    score = parsed["answerability_likelihood"]
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


async def test_temperature_and_seed_forwarded():
    """temperature and seed from model_options are forwarded to the API call."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.TEMPERATURE: 0.5, ModelOption.SEED: 42},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    assert call_kwargs.kwargs.get("temperature") == 0.5
    assert call_kwargs.kwargs.get("seed") == 42


async def test_no_adapter_raises_valueerror():
    """Calling an intrinsic with no registered adapter raises ValueError."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    ctx = _make_context()

    with pytest.raises(ValueError, match="has no adapter"):
        await mfuncs.aact(Intrinsic("answerability"), ctx, backend, strategy=None)


def test_remove_adapter_frees_name_for_reuse():
    """Removing a composed adapter frees its name for a fresh registration."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    qualified_name = "answerability_alora"
    first = backend._added_adapters[qualified_name]
    replacement = _embedded_adapter_from_entry(
        intrinsic_name="answerability", technology="alora"
    )

    # While the name is occupied, the registration is refused.
    backend.add_adapter(replacement, config=deepcopy(_SIMPLE_CONFIG))
    assert backend._added_adapters[qualified_name] is first

    backend.remove_adapter(qualified_name)

    assert qualified_name not in backend.list_adapters()

    backend.add_adapter(replacement, config=deepcopy(_SIMPLE_CONFIG))

    assert backend._added_adapters[qualified_name] is replacement


def test_remove_composed_adapter_clears_cached_config():
    """Removing a composed adapter clears both OpenAI backend registries."""
    backend = _make_backend_with_composed_adapter(_SIMPLE_CONFIG)
    qualified_name = "answerability_alora"

    backend.remove_adapter(qualified_name)

    assert qualified_name not in backend._added_adapters
    assert qualified_name not in backend._composed_adapter_configs


def test_add_adapter_refuses_second_adapter_for_a_capability():
    """A backend holds one adapter per capability; switching means freeing first."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    lora = _embedded_adapter_from_entry(
        intrinsic_name="answerability", technology="lora"
    )

    with pytest.raises(ValueError, match=r"remove_adapter\('answerability_alora'\)"):
        backend.add_adapter(lora, config=deepcopy(_SIMPLE_CONFIG))
    assert backend.list_adapters() == ["answerability_alora"]

    backend.remove_adapter("answerability_alora")
    backend.add_adapter(lora, config=deepcopy(_SIMPLE_CONFIG))
    assert backend.list_adapters() == ["answerability_lora"]


def test_add_adapter_guard_matches_capability_as_well_as_name():
    """`requirement-check`'s capability is `requirement_check`; both spellings collide."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry(
            intrinsic_name="requirement-check", technology="alora"
        ),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    other = _embedded_adapter_from_entry(
        intrinsic_name="requirement_check", technology="lora"
    )

    with pytest.raises(ValueError, match="one adapter per capability"):
        backend.add_adapter(other, config=deepcopy(_SIMPLE_CONFIG))


def test_resolve_adapter_conflicting_filter_on_warm_hit_raises():
    from mellea.backends.adapters import AdapterType

    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)

    with pytest.raises(ValueError, match="excludes"):
        backend.resolve_adapter("answerability", adapter_types=(AdapterType.LORA,))
    assert (
        backend.resolve_adapter(
            "answerability", adapter_types=(AdapterType.ALORA,)
        ).identity.adapter_type
        == "alora"
    )


def test_resolve_adapter_embedded_filter_accepts_or_refuses_served_type():
    """The served model fixes the adapter type; the filter accepts or refuses it."""
    from mellea.backends.adapters import AdapterType

    served = [
        (
            _embedded_adapter_from_entry(
                intrinsic_name="answerability", technology="alora"
            ),
            deepcopy(_SIMPLE_CONFIG),
        )
    ]
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    with patch(
        "mellea.backends.adapters.adapter._discover_embedded_adapters",
        return_value=(served, {}),
    ):
        with pytest.raises(ValueError, match="serves it as \\('alora',\\)"):
            backend.resolve_adapter("answerability", adapter_types=(AdapterType.LORA,))
        assert backend.list_adapters() == []

        adapter = backend.resolve_adapter(
            "answerability", adapter_types=(AdapterType.ALORA,)
        )
    assert adapter.identity.adapter_type == "alora"


def _duplicated_index():
    """An embedded index listing both an aLoRA and a LoRA for answerability, LoRA first."""
    return [
        (
            _embedded_adapter_from_entry(
                intrinsic_name="answerability", technology="lora"
            ),
            deepcopy(_SIMPLE_CONFIG),
        ),
        (
            _embedded_adapter_from_entry(
                intrinsic_name="answerability", technology="alora"
            ),
            deepcopy(_SIMPLE_CONFIG),
        ),
    ]


def test_dedupe_embedded_adapters_prefers_alora_and_logs(caplog):
    from mellea.backends.adapters.adapter import _dedupe_embedded_adapters

    probe = (
        _embedded_adapter_from_entry(
            intrinsic_name="answerability_probe", technology="probe"
        ),
        deepcopy(_SIMPLE_CONFIG),
    )
    with caplog.at_level(logging.WARNING):
        picked = _dedupe_embedded_adapters([*_duplicated_index(), probe])

    assert [(a.identity.name, a.identity.adapter_type) for a, _ in picked] == [
        ("answerability", "alora"),
        ("answerability_probe", "lora"),
    ]
    assert "skipping 'answerability_lora'" in caplog.text


@pytest.mark.parametrize(
    ("adapter_types", "expected"), [(None, "alora"), (("lora",), "lora")]
)
def test_resolve_adapter_duplicated_index_filters_then_dedupes(adapter_types, expected):
    from mellea.backends.adapters import AdapterType

    allowed = (
        None if adapter_types is None else tuple(AdapterType(t) for t in adapter_types)
    )
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    with patch(
        "mellea.backends.adapters.adapter._discover_embedded_adapters",
        return_value=(_duplicated_index(), {}),
    ):
        adapter = backend.resolve_adapter("answerability", adapter_types=allowed)

    assert adapter.identity.adapter_type == expected
    assert backend.list_adapters() == [f"answerability_{expected}"]


def test_register_embedded_adapter_model_duplicated_index_registers_one():
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    with patch(
        "mellea.backends.openai._discover_embedded_adapters",
        return_value=(_duplicated_index(), {}),
    ):
        names = backend.register_embedded_adapter_model("some/switch-model")

    assert names == ["answerability"]
    assert backend.list_adapters() == ["answerability_alora"]


def _backend_with_answerability_lora_and_switch_source():
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry(intrinsic_name="answerability", technology="lora"),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    discovered = [
        (
            _embedded_adapter_from_entry(intrinsic_name=name, technology=tech),
            deepcopy(_SIMPLE_CONFIG),
        )
        for name, tech in [
            ("citations", "lora"),
            ("answerability", "alora"),
            ("query_rewrite", "lora"),
        ]
    ]
    return backend, discovered


def test_register_embedded_adapter_model_skips_conflicting_capability(caplog):
    """A bulk load skips a capability that is already registered and loads the rest."""
    backend, discovered = _backend_with_answerability_lora_and_switch_source()

    with (
        patch(
            "mellea.backends.openai._discover_embedded_adapters",
            return_value=(discovered, {}),
        ),
        caplog.at_level(logging.WARNING),
    ):
        names = backend.register_embedded_adapter_model("some/switch-model")

    assert names == ["citations", "query_rewrite"]
    assert sorted(backend.list_adapters()) == [
        "answerability_lora",
        "citations_lora",
        "query_rewrite_lora",
    ]
    assert "Cannot register 'answerability_alora'" in caplog.text


def test_register_embedded_adapter_model_named_conflict_raises():
    """Requesting one adapter whose capability is already registered raises."""
    backend, discovered = _backend_with_answerability_lora_and_switch_source()
    answerability = [e for e in discovered if e[0].identity.name == "answerability"]

    with (
        patch(
            "mellea.backends.openai._discover_embedded_adapters",
            return_value=(answerability, {}),
        ),
        pytest.raises(ValueError, match=r"Cannot register 'answerability_alora'"),
    ):
        backend.register_embedded_adapter_model(
            "some/switch-model", intrinsic_name="answerability"
        )

    assert backend.list_adapters() == ["answerability_lora"]


async def test_intrinsic_lookup_is_name_only():
    """Generation looks the adapter up by name, with no type filter."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_simple_chat_completion()
    )
    with (
        patch.object(backend, "_find_adapter", wraps=backend._find_adapter) as spy,
        patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ),
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), _make_context(), backend, strategy=None
        )
        await mot.avalue()
    spy.assert_any_call("answerability")


def test_remove_unregistered_adapter_is_noop(caplog):
    """Removing an unknown adapter logs the event and returns without error."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)

    with caplog.at_level(logging.INFO):
        backend.remove_adapter("never_registered_lora")

    assert "adapter was not registered" in caplog.text


async def test_streaming_raises():
    """Intrinsics do not support streaming — should raise NotImplementedError."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()

    with pytest.raises(NotImplementedError, match="do not support streaming"):
        await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.STREAM: True},
        )


async def test_model_options_override_io_yaml_defaults():
    """User-provided temperature and seed override io.yaml parameter defaults."""
    backend = _make_backend_with_adapter(_CONFIG_WITH_TEMP_AND_SEED)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.TEMPERATURE: 0.5, ModelOption.SEED: 42},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    # User values (0.5, 42) must win over io.yaml defaults (1.0, 99).
    assert call_kwargs.kwargs.get("temperature") == 0.5
    assert call_kwargs.kwargs.get("seed") == 42
    # io.yaml parameters not overridden by the user should still be present.
    assert call_kwargs.kwargs.get("max_completion_tokens") == 64


async def test_openai_backend_rejects_model_option_on_intrinsic_path():
    """Regression (#1575): intrinsic calls reject per-call model selection.

    Without this check, `model` survives the user option overlay after adapter
    activation and collides with the backend's fixed OpenAI client argument.
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()

    with pytest.raises(ValueError, match="model cannot be set via model_options"):
        await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={"model": "answerability_alora"},
        )


async def test_model_options_forwarded():
    """All applicable model options are forwarded to the API call."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={
                ModelOption.TEMPERATURE: 0.5,
                ModelOption.MAX_NEW_TOKENS: 100,
                ModelOption.SYSTEM_PROMPT: "You are helpful",
            },
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    # Temperature is forwarded.
    assert call_kwargs.kwargs.get("temperature") == 0.5
    # MAX_NEW_TOKENS is remapped to max_completion_tokens and forwarded.
    assert call_kwargs.kwargs.get("max_completion_tokens") == 100
    # SYSTEM_PROMPT is added to messages, not to api_params.
    messages = call_kwargs.kwargs.get("messages", [])
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are helpful"
    # Sentinel keys must not leak as raw sentinel strings.
    all_kwargs = {**call_kwargs.kwargs}
    assert ModelOption.MAX_NEW_TOKENS not in all_kwargs
    assert ModelOption.SYSTEM_PROMPT not in all_kwargs


async def test_reasoning_effort_user_overrides_io_yaml():
    """User THINKING overrides reasoning_effort from io.yaml without duplicate kwargs."""
    backend = _make_backend_with_adapter(_CONFIG_WITH_REASONING_EFFORT)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.THINKING: "high"},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    # User "high" must override io.yaml "low".
    assert call_kwargs.kwargs.get("reasoning_effort") == "high"


async def test_no_system_prompt_omitted():
    """When SYSTEM_PROMPT is not provided, no system message is prepended."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    messages = call_kwargs.kwargs.get("messages", [])
    # No system message should be prepended.
    assert all(m.get("role") != "system" for m in messages)


async def test_reasoning_effort_from_io_yaml_only():
    """reasoning_effort from io.yaml passes through when user doesn't set THINKING."""
    backend = _make_backend_with_adapter(_CONFIG_WITH_REASONING_EFFORT)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    assert call_kwargs.kwargs.get("reasoning_effort") == "low"


async def test_reasoning_effort_bool_true():
    """THINKING: True sets reasoning_effort='medium' and chat_template_kwargs.enable_thinking=True."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.THINKING: True},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    assert call_kwargs.kwargs.get("reasoning_effort") == "medium"
    extra_body = call_kwargs.kwargs.get("extra_body", {})
    assert extra_body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    # adapter_name must survive the merge — the THINKING block must not clobber it.
    assert (
        extra_body.get("chat_template_kwargs", {}).get("adapter_name")
        == "answerability"
    )


async def test_user_extra_body_merges_into_intrinsic_extra_body():
    """User extra_body merges with intrinsic adapter keys without duplicate kwargs."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={
                ModelOption.THINKING: True,
                "extra_body": {
                    "guided_json": {"type": "string"},
                    "chat_template_kwargs": {"caller_key": "caller-value"},
                },
            },
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert "extra_body" in call_kwargs
    extra_body = call_kwargs["extra_body"]
    assert extra_body["guided_json"] == {"type": "string"}
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"
    assert extra_body["chat_template_kwargs"]["enable_thinking"] is True
    assert extra_body["chat_template_kwargs"]["caller_key"] == "caller-value"
    assert "documents" not in extra_body
    assert call_kwargs["reasoning_effort"] == "medium"


async def test_documents_mirrored_into_chat_template_kwargs():
    """Documents ride in chat_template_kwargs as well as the top-level field.

    vLLM reads the top-level `documents` field, but llama-server and other
    OpenAI-compatible servers drop unknown top-level fields and only reach
    chat-template variables through `chat_template_kwargs`. Without the
    mirror, the Granite Switch template's `documents` variable never renders
    there and every RAG adapter sees an empty document set (issue #1735).
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = ChatContext().add(
        Message(
            "user",
            "What is the square root of 4?",
            documents=[Document("The square root of 4 is 2.")],
        )
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx, backend, strategy=None
        )
        await mot.avalue()

    extra_body = mock_create.call_args.kwargs["extra_body"]
    assert extra_body["documents"]
    assert extra_body["chat_template_kwargs"]["documents"] == extra_body["documents"]
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"


async def test_user_chat_template_kwargs_documents_not_overwritten():
    """A caller-supplied chat_template_kwargs.documents wins over the mirror."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = ChatContext().add(
        Message(
            "user",
            "What is the square root of 4?",
            documents=[Document("The square root of 4 is 2.")],
        )
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    caller_docs = [{"text": "caller document"}]
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={
                "extra_body": {"chat_template_kwargs": {"documents": caller_docs}}
            },
        )
        await mot.avalue()

    extra_body = mock_create.call_args.kwargs["extra_body"]
    assert extra_body["chat_template_kwargs"]["documents"] == caller_docs
    # The top-level field still carries the documents derived from the
    # context, not the caller's override.
    assert extra_body["documents"] == [{"text": "The square root of 4 is 2."}]
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"


_ANSWERABILITY_SCHEMA = {"type": "string", "enum": ["answerable", "unanswerable"]}


async def test_response_format_sent_alongside_structured_outputs():
    """The io.yaml schema rides in `response_format` as well as `structured_outputs`.

    `structured_outputs` is vLLM's own field; llama-server ignores it and only
    constrains decoding from the OpenAI-standard `response_format`, so without
    this every adapter runs unconstrained there.
    """
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"answerable"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), _make_context(), backend, strategy=None
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answerability", "schema": _ANSWERABILITY_SCHEMA},
    }
    # vLLM's own field is untouched.
    assert call_kwargs["extra_body"]["structured_outputs"] == {
        "json": _ANSWERABILITY_SCHEMA
    }


async def test_user_structured_outputs_drives_response_format():
    """A caller's `extra_body.structured_outputs` override is the schema mirrored."""
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"yes"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    caller_schema = {"type": "string", "enum": ["yes", "no"]}
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={
                "extra_body": {"structured_outputs": {"json": caller_schema}}
            },
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["extra_body"]["structured_outputs"] == {"json": caller_schema}
    assert call_kwargs["response_format"]["json_schema"]["schema"] == caller_schema


@pytest.mark.parametrize(
    "caller_format",
    [
        {"type": "json_object"},
        {"type": "text"},
        {
            "type": "json_schema",
            "json_schema": {"name": "caller", "schema": {"type": "string"}},
        },
    ],
    ids=["json_object", "text", "json_schema"],
)
async def test_user_response_format_not_overwritten(caller_format):
    """A caller's `response_format` wins and the io.yaml constraint is dropped.

    vLLM layers `response_format` over `structured_outputs`, so leaving the
    io.yaml `json` in place would reject `json_object` and ignore `text`.
    """
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"answerable"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={"response_format": caller_format},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["response_format"] == caller_format
    assert "structured_outputs" not in call_kwargs["extra_body"]


async def test_user_extra_body_response_format_drops_io_yaml_constraint():
    """A caller's `extra_body.response_format` wins like a top-level one.

    The SDK merges `extra_body` over the typed kwargs, so leaving the io.yaml
    `structured_outputs` or the mirrored `response_format` in place would send
    two constraints and vLLM would reject the request.
    """
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"answerable"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    caller_format = {"type": "json_object"}
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={"extra_body": {"response_format": caller_format}},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["extra_body"]["response_format"] == caller_format
    assert "structured_outputs" not in call_kwargs["extra_body"]
    assert "response_format" not in call_kwargs


async def test_user_response_format_none_keeps_io_yaml_constraint():
    """`response_format=None` counts as unset, so the io.yaml schema still goes out."""
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"answerable"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={"response_format": None},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["extra_body"]["structured_outputs"] == {
        "json": _ANSWERABILITY_SCHEMA
    }
    assert call_kwargs["response_format"]["json_schema"]["schema"] == (
        _ANSWERABILITY_SCHEMA
    )


async def test_user_response_format_keeps_user_structured_outputs():
    """A caller who sets both fields gets both, unchanged."""
    backend = _make_backend_with_adapter(
        {**_SIMPLE_CONFIG, "response_format": _ANSWERABILITY_SCHEMA}
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion('"yes"'))

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    caller_format = {"type": "text"}
    caller_structured = {"regex": "yes|no"}
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={
                "response_format": caller_format,
                "extra_body": {"structured_outputs": caller_structured},
            },
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["response_format"] == caller_format
    assert call_kwargs["extra_body"]["structured_outputs"] == caller_structured


async def test_user_extra_body_cannot_override_embedded_adapter():
    """The resolved embedded adapter overrides a caller-supplied adapter_name."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={
                "extra_body": {
                    "chat_template_kwargs": {"adapter_name": "caller-selected"}
                }
            },
        )
        await mot.avalue()

    extra_body = mock_create.call_args.kwargs["extra_body"]
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"


@pytest.mark.parametrize(
    ("field", "value"),
    [("model", "other-model"), ("messages", []), ("stream", True), ("tools", [])],
)
async def test_intrinsic_extra_body_rejects_protected_request_fields(
    field: str, value: object
):
    """Provider-specific extra_body values cannot override intrinsic invariants."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()

    with pytest.raises(
        ValueError,
        match=rf"extra_body cannot override intrinsic request fields: {field}",
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={"extra_body": {field: value}},
        )
        await mot.avalue()


async def test_user_extra_body_without_thinking():
    """User extra_body merges when THINKING is unset; the #1241 reproduction."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={"extra_body": {"guided_json": {"type": "string"}}},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args.kwargs
    extra_body = call_kwargs["extra_body"]
    assert extra_body["guided_json"] == {"type": "string"}
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "answerability"
    assert "documents" not in extra_body
    assert "reasoning_effort" not in call_kwargs


async def test_user_extra_body_is_not_mutated():
    """The caller's extra_body dict survives the merge unchanged."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    user_extra_body = {
        "guided_json": {"type": "string"},
        "chat_template_kwargs": {"caller_key": "caller-value"},
    }
    original = deepcopy(user_extra_body)

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={"extra_body": user_extra_body},
        )
        await mot.avalue()

    assert user_extra_body == original


async def test_reasoning_effort_bool_false():
    """THINKING: False sets chat_template_kwargs.enable_thinking=False and
    reasoning_effort="none" (Ollama /v1 disables thinking only via
    reasoning_effort; absence means the model default, which is ON for
    e.g. granite4.2)."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options={ModelOption.THINKING: False},
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    assert call_kwargs.kwargs.get("reasoning_effort") == "none", (
        "reasoning_effort should be 'none' for THINKING=False "
        "(disables thinking on Ollama /v1, which defaults it on)"
    )
    extra_body = call_kwargs.kwargs.get("extra_body", {})
    assert extra_body.get("chat_template_kwargs", {}).get("enable_thinking") is False
    # adapter_name must survive the merge — the THINKING block must not clobber it.
    assert (
        extra_body.get("chat_template_kwargs", {}).get("adapter_name")
        == "answerability"
    )


async def test_tools_passed_to_api():
    """Tools are forwarded to chat.completions.create when tool_calls=True."""
    from mellea.backends.tools import MelleaTool

    def get_temperature(location: str) -> int:
        """Returns the temperature of a city.

        Args:
            location: A city name.
        """
        return 21

    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = _make_context()
    mock_create = AsyncMock(return_value=_simple_chat_completion())

    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            tool_calls=True,
            model_options={
                ModelOption.TOOLS: [MelleaTool.from_callable(get_temperature)]
            },
        )
        await mot.avalue()

    call_kwargs = mock_create.call_args
    tools = call_kwargs.kwargs.get("tools")
    assert tools is not None
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "get_temperature"


# ---------------------------------------------------------------------------
# Requirement rerouting requires a context the adapter can actually judge
# ---------------------------------------------------------------------------


def _make_backend_with_requirement_adapter() -> OpenAIBackend:
    """Return a backend whose `requirement-check` aLoRA would capture Requirements."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry(
            intrinsic_name="requirement-check", technology="alora"
        ),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    return backend


async def test_alora_requirement_over_a_context_that_renders_nothing_raises():
    """An explicit `ALoraRequirement` cannot be honoured over an empty generation view.

    The `requirement-check` adapter judges the last assistant turn of the conversation it
    is handed, and this path never renders the requirement template, so there is no inlined
    output to fall back on. Asking for the adapter anyway is a caller error, not something
    to silently downgrade.
    """
    backend = _make_backend_with_requirement_adapter()
    ctx = SimpleContext().add(ModelOutputThunk("The capital of France is Paris."))

    with pytest.raises(ValueError, match="renders no conversation"):
        await ALoraRequirement("must mention Paris").validate(backend, ctx)


async def test_alora_requirement_raises_when_adapter_not_registered():
    """An explicit `ALoraRequirement` raises when no matching adapter is registered.

    The backend has no `requirement-check` adapter added. A plain `Requirement`
    in this situation falls back to LLMaJ, but an explicit `ALoraRequirement`
    must raise.
    """
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )

    with pytest.raises(ValueError, match="no 'requirement-check' adapter registered"):
        await ALoraRequirement("must mention Paris").validate(backend, ctx)


async def test_alora_requirement_runs_a_registered_lora():
    """An explicit `ALoraRequirement` runs whatever is registered under its name, not only an aLoRA."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry(
            intrinsic_name="requirement-check", technology="lora"
        ),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            ALoraRequirement("must mention Paris"), ctx, backend, strategy=None
        )
        await mot.avalue()

    mock_create.assert_called_once()
    extra_body = mock_create.call_args.kwargs.get("extra_body", {})
    assert extra_body["chat_template_kwargs"]["adapter_name"] == "requirement-check"


async def test_plain_requirement_falls_back_when_adapter_not_registered():
    """A plain `Requirement` falls back to LLMaJ when no adapter is registered.

    The raise and the fallback are one `isinstance` check apart in
    `_generate_from_context`. This test ensures that check doesn't also raise
    for a plain `Requirement`, leaving most users (who never register the
    adapter) unable to use requirements at all.
    """
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )

    mock_create = AsyncMock(return_value=_simple_chat_completion("yes"))
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        result = await Requirement("must mention Paris").validate(backend, ctx)

    assert mock_create.await_count == 1, "should fall through to LLMaJ generation"
    assert bool(result) is True


@pytest.mark.parametrize(("technology", "rerouted"), [("alora", True), ("lora", False)])
async def test_plain_requirement_reroutes_to_an_alora_but_not_a_lora(
    caplog, technology, rerouted
):
    """A plain `Requirement` reroutes to a registered aLoRA; a LoRA falls back and warns."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry(
            intrinsic_name="requirement-check", technology=technology
        ),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )

    with (
        patch.object(
            OpenAIBackend, "_generate_from_intrinsic", new_callable=AsyncMock
        ) as mock_intrinsic,
        patch.object(
            OpenAIBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        caplog.at_level("WARNING"),
    ):
        await backend._generate_from_context(
            Requirement("must mention Paris"), ctx, model_options={}
        )

    assert mock_intrinsic.await_count == int(rerouted)
    assert mock_standard.await_count == int(not rerouted)
    assert ("registered as 'lora'" in caplog.text) is not rerouted


async def test_plain_requirement_reroutes_to_a_registered_prompt():
    backend = _plain_backend()
    backend.add_adapter(
        _prompt_adapter("requirement-check"),
        config={**_SIMPLE_CONFIG, "instruction": "Check: {requirement}"},
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )
    mock_create = AsyncMock(return_value=_simple_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Requirement("must mention Paris"), ctx, backend, strategy=None
        )
        await mot.avalue()

    mock_create.assert_called_once()
    messages = mock_create.call_args.kwargs["messages"]
    assert messages[-1]["content"] == "Check: must mention Paris"


@pytest.mark.parametrize("routing_off", ["llmaj_requirement", "default_off"])
async def test_requirement_that_never_reroutes_does_not_warn_about_a_lora(
    caplog, routing_off
):
    """No skipped-LoRA warning when the requirement would not reroute anyway."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.default_to_constraint_checking_alora = routing_off != "default_off"
    backend.add_adapter(
        _embedded_adapter_from_entry(
            intrinsic_name="requirement-check", technology="lora"
        ),
        config=deepcopy(_SIMPLE_CONFIG),
    )
    action = (
        LLMaJRequirement("must mention Paris")
        if routing_off == "llmaj_requirement"
        else Requirement("must mention Paris")
    )
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )

    with (
        patch.object(
            OpenAIBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
        caplog.at_level("WARNING"),
    ):
        await backend._generate_from_context(action, ctx, model_options={})

    mock_standard.assert_awaited_once()
    assert "registered as 'lora'" not in caplog.text


async def test_requirement_that_is_both_alora_and_llmaj_uses_llmaj():
    """A requirement subclassing both `ALoraRequirement` and `LLMaJRequirement` is judged."""

    class _JudgedALoraRequirement(ALoraRequirement, LLMaJRequirement):
        pass

    backend = _make_backend_with_requirement_adapter()
    ctx = (
        ChatContext()
        .add(Message("user", "What is the capital of France?"))
        .add(ModelOutputThunk("The capital of France is Paris."))
    )

    with (
        patch.object(
            OpenAIBackend, "_generate_from_intrinsic", new_callable=AsyncMock
        ) as mock_intrinsic,
        patch.object(
            OpenAIBackend, "generate_from_chat_context", new_callable=AsyncMock
        ) as mock_standard,
    ):
        await backend._generate_from_context(
            _JudgedALoraRequirement("must mention Paris", "requirement-check"),
            ctx,
            model_options={},
        )

    mock_intrinsic.assert_not_awaited()
    mock_standard.assert_awaited_once()


async def test_plain_requirement_over_empty_view_falls_back_to_llmaj(caplog):
    """Auto-rerouting is an optimisation, so a plain `Requirement` degrades instead.

    The reroute is mellea's choice rather than the caller's, so an unusable adapter must
    not break validation: it falls through to LLM-as-a-judge, whose template inlines the
    output and therefore still works over a context that renders nothing.
    """
    backend = _make_backend_with_requirement_adapter()
    ctx = SimpleContext().add(ModelOutputThunk("The capital of France is Paris."))

    mock_create = AsyncMock(return_value=_simple_chat_completion("yes"))
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with (
        patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ),
        patch.object(
            OpenAIBackend, "_generate_from_intrinsic", new_callable=AsyncMock
        ) as mock_intrinsic,
        caplog.at_level(logging.WARNING),
    ):
        await Requirement("must mention Paris").validate(backend, ctx)

    mock_intrinsic.assert_not_called()
    assert mock_create.await_count == 1, (
        "should fall through to ordinary chat generation"
    )
    sent = mock_create.await_args.kwargs["messages"]
    assert any("The capital of France is Paris." in str(m) for m in sent), (
        "the LLMaJ template must inline the output, which is what makes validation still"
        " work over a context that renders no history"
    )
    assert "not rerouting requirements" in caplog.text


_WAV_B64 = base64.b64encode(
    b"RIFF$\x00\x00\x00WAVEfmt "
    b"\x10\x00\x00\x00\x01\x00\x01\x00"
    b"@\x1f\x00\x00\x80>\x00\x00"
    b"\x02\x00\x10\x00data\x00\x00\x00\x00"
).decode()


def _audio_cases():
    """Both audio block types, since each reached the rewriter by a different route."""
    from mellea.core import AudioBlock, AudioUrlBlock

    return [
        pytest.param(AudioBlock(_WAV_B64, format="wav"), id="AudioBlock"),
        pytest.param(
            AudioUrlBlock("https://example.com/clip.wav", format="wav"),
            id="AudioUrlBlock",
        ),
    ]


@pytest.mark.parametrize("audio_block", _audio_cases())
async def test_intrinsic_path_rejects_audio_with_actionable_error(audio_block):
    """Audio in an intrinsic context must fail clearly, not as a pydantic dump.

    `IntrinsicsRewriter` validates the conversation against a strict `ChatCompletion`
    whose message `content` must be a plain string, so a multimodal content list raises
    a dozen validation errors naming message variants the caller never chose. The guard
    turns that into one sentence. `LocalHFBackend` guards its intrinsic path the same way.
    """
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = ChatContext().add(Message("user", "Is the sky blue?", audio=[audio_block]))
    mock_create = AsyncMock(return_value=_simple_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        with pytest.raises(ValueError, match="does not support audio on the intrinsic"):
            mot, _ = await mfuncs.aact(
                Intrinsic("answerability"), ctx, backend, strategy=None
            )
            await mot.avalue()

    mock_create.assert_not_called()


async def test_intrinsic_path_does_not_download_audio_it_will_reject():
    """The guard runs before the prefetch, so a rejected URL block is never fetched."""
    from mellea.core import AudioUrlBlock

    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    ctx = ChatContext().add(
        Message(
            "user",
            "Is the sky blue?",
            audio=[AudioUrlBlock("https://example.com/clip.wav", format="wav")],
        )
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_simple_chat_completion()
    )

    with (
        patch(
            "mellea.core.base._cached_download_audio_as_base64", return_value=_WAV_B64
        ) as mock_dl,
        patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ),
    ):
        with pytest.raises(ValueError, match="does not support audio on the intrinsic"):
            mot, _ = await mfuncs.aact(
                Intrinsic("answerability"), ctx, backend, strategy=None
            )
            await mot.avalue()

    mock_dl.assert_not_called()


def test_register_embedded_adapter_model_refused_duplicate_does_not_clobber_cached_config():
    """register_embedded_adapter_model() must not overwrite a live adapter's cached
    config, or falsely report it as (re-)registered, when add_adapter() refuses
    a duplicate name.

    Regression: add_adapter() silently refuses (logs a warning, returns) rather
    than raising for an already-registered qualified name. The loop here used to
    write `discovered`'s config into `_composed_adapter_configs` and append the
    name unconditionally — mirrors the identical bug fixed on LocalHFBackend.
    """
    from mellea.backends.adapters._core import (
        Adapter as _AdapterCore,
        EmbeddedBinding as _EmbeddedBinding,
        Identity as _Identity,
    )
    from mellea.backends.adapters.io_contracts import get_io_contract

    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )

    def _make_composed():
        return _AdapterCore(
            identity=_Identity(
                name="answerability", adapter_type="alora", capability="answerability"
            ),
            io_contract=get_io_contract("answerability"),
            weights=_EmbeddedBinding(),
        )

    first_config = {"version": "first"}
    with patch(
        "mellea.backends.openai._discover_embedded_adapters",
        return_value=([(_make_composed(), first_config)], {}),
    ):
        names = backend.register_embedded_adapter_model(
            "some/repo", intrinsic_name="answerability"
        )
    assert names == ["answerability"]
    assert backend._composed_adapter_configs["answerability_alora"] is first_config

    second_config = {"version": "second"}
    with patch(
        "mellea.backends.openai._discover_embedded_adapters",
        return_value=([(_make_composed(), second_config)], {}),
    ):
        names = backend.register_embedded_adapter_model(
            "some/other-repo", intrinsic_name="answerability"
        )

    assert names == []
    assert backend._composed_adapter_configs["answerability_alora"] is first_config


# ---------------------------------------------------------------------------
# One-token decisions: exact label ids on vLLM
# ---------------------------------------------------------------------------

_DECISION_CONFIG = {
    "model": None,
    "response_format": None,
    "transformations": [{"type": "first_token", "labels": ["A", "B"]}],
    "instruction": None,
    "parameters": {"max_completion_tokens": 1, "temperature": 0.0},
    "sentence_boundaries": None,
}


def _decision_chat_completion() -> ChatCompletion:
    return ChatCompletion(
        id="test-decision",
        created=0,
        model="granite-switch",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="length",
                message=ChatCompletionMessage(role="assistant", content="A"),
                logprobs=ChoiceLogprobs(
                    content=[
                        ChatCompletionTokenLogprob(
                            token="A",
                            logprob=-0.1,
                            bytes=[65],
                            top_logprobs=[
                                TopLogprob(token="A", logprob=-0.1, bytes=[65]),
                                TopLogprob(token="B", logprob=-2.4, bytes=[66]),
                            ],
                        )
                    ]
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
    )


async def _run_decision_call(backend: OpenAIBackend) -> dict:
    """Drive one decision intrinsic call and return the create() kwargs."""
    mock_create = AsyncMock(return_value=_decision_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            _make_context(),
            backend,
            strategy=None,
            model_options={ModelOption.TEMPERATURE: 0.0},
        )
        await mot.avalue()
    return dict(mock_create.call_args.kwargs)


async def test_decision_requests_exact_label_ids_when_available():
    """A server that can score exact token ids is asked for the label ids."""
    backend = _make_backend_with_adapter(_DECISION_CONFIG)
    with patch.object(
        OpenAIBackend, "_vllm_label_token_ids", return_value=[32, 33]
    ) as ids:
        kwargs = await _run_decision_call(backend)
    ids.assert_called_once_with(["A", "B"])
    assert kwargs["extra_body"]["logprob_token_ids"] == [32, 33]
    # top-K is still requested: it is the fallback for the sampled token.
    assert kwargs["top_logprobs"] >= 1


async def test_decision_falls_back_to_top_k_without_label_ids():
    """No exact-id support (other server, old vLLM): the request is unchanged."""
    backend = _make_backend_with_adapter(_DECISION_CONFIG)
    with patch.object(OpenAIBackend, "_vllm_label_token_ids", return_value=None):
        kwargs = await _run_decision_call(backend)
    assert "logprob_token_ids" not in kwargs["extra_body"]
    # No schema, so no grammar constrains the one-token readout on any server.
    assert "response_format" not in kwargs
    assert "structured_outputs" not in kwargs["extra_body"]
    assert kwargs["logprobs"] is True


async def test_non_decision_intrinsic_never_asks_for_label_ids():
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    with patch.object(OpenAIBackend, "_vllm_label_token_ids") as ids:
        mock_create = AsyncMock(return_value=_simple_chat_completion())
        mock_client = MagicMock()
        mock_client.chat.completions.create = mock_create
        with patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ):
            mot, _ = await mfuncs.aact(
                Intrinsic("answerability"), _make_context(), backend, strategy=None
            )
            await mot.avalue()
    ids.assert_not_called()
    assert "logprob_token_ids" not in mock_create.call_args.kwargs["extra_body"]


def _label_id_backend() -> OpenAIBackend:
    return OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )


def test_label_ids_used_for_vllm_030_and_cached():
    from packaging.version import Version

    backend = _label_id_backend()
    with (
        patch(
            "mellea.backends.openai.vllm_server_version", return_value=Version("0.30.0")
        ) as ver,
        patch(
            "mellea.backends.openai.vllm_tokenize_single_tokens", return_value=[32, 33]
        ) as tok,
    ):
        assert backend._vllm_label_token_ids(["A", "B"]) == [32, 33]
        assert backend._vllm_label_token_ids(["A", "B"]) == [32, 33]
    assert ver.call_count == 1 and tok.call_count == 1  # cached


@pytest.mark.parametrize("version", [None, "0.29.0"], ids=["not-vllm", "old-vllm"])
def test_label_ids_not_used_for_other_or_old_servers(version):
    from packaging.version import Version

    backend = _label_id_backend()
    with (
        patch(
            "mellea.backends.openai.vllm_server_version",
            return_value=Version(version) if version else None,
        ),
        patch("mellea.backends.openai.vllm_tokenize_single_tokens") as tok,
    ):
        assert backend._vllm_label_token_ids(["A", "B"]) is None
    tok.assert_not_called()


def test_label_ids_not_used_beyond_vllm_cap():
    from packaging.version import Version

    backend = _label_id_backend()
    labels = [f"L{i}" for i in range(129)]
    with (
        patch(
            "mellea.backends.openai.vllm_server_version", return_value=Version("0.30.0")
        ),
        patch("mellea.backends.openai.vllm_tokenize_single_tokens") as tok,
    ):
        assert backend._vllm_label_token_ids(labels) is None
    tok.assert_not_called()


def test_label_ids_fall_back_when_a_label_is_not_one_token():
    from packaging.version import Version

    backend = _label_id_backend()
    with (
        patch(
            "mellea.backends.openai.vllm_server_version", return_value=Version("0.30.0")
        ),
        patch(
            "mellea.backends.openai.vllm_tokenize_single_tokens",
            side_effect=ValueError("encodes to [1, 2]"),
        ),
    ):
        assert backend._vllm_label_token_ids(["AB"]) is None


# ---------------------------------------------------------------------------
# Probe slots
# ---------------------------------------------------------------------------

_PROBE_CONFIG = {
    "model": None,
    "response_format": None,
    "transformations": [{"type": "first_token", "labels": ["no", "yes"]}],
    "instruction": None,
    "parameters": {"temperature": 0.0, "max_completion_tokens": 1},
    "sentence_boundaries": None,
}


def _probe_chat_completion() -> ChatCompletion:
    return ChatCompletion(
        id="test-probe",
        created=0,
        model="granite-switch",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="length",
                message=ChatCompletionMessage(role="assistant", content="yes"),
                logprobs=ChoiceLogprobs(
                    content=[
                        ChatCompletionTokenLogprob(
                            token="yes",
                            logprob=math.log(0.985),
                            bytes=None,
                            top_logprobs=[
                                TopLogprob(token="yes", logprob=math.log(0.985)),
                                TopLogprob(token="no", logprob=math.log(0.015)),
                            ],
                        )
                    ]
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
    )


async def test_probe_slot_is_called_and_read_through_call_intrinsic():
    """A probe slot is activated by adapter_name and returns label logprobs."""
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry("answerability_probe", "probe"),
        config=_PROBE_CONFIG,
    )
    mock_create = AsyncMock(return_value=_probe_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    with (
        patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ),
        patch.object(OpenAIBackend, "_vllm_label_token_ids", return_value=None),
    ):
        result = await asyncio.to_thread(
            call_intrinsic, "answerability_probe", _make_context(), backend
        )
    kwargs = mock_create.call_args.kwargs
    assert kwargs["extra_body"]["chat_template_kwargs"]["adapter_name"] == (
        "answerability_probe"
    )
    assert "response_format" not in kwargs or kwargs["response_format"] is None
    assert result["token"] == "yes"
    assert result["labels"] == ["no", "yes"]
    probs = {k: math.exp(v) for k, v in result["label_logprobs"].items()}
    assert probs == pytest.approx({"yes": 0.985, "no": 0.015})


async def test_probe_label_order_comes_from_io_yaml():
    """A probe's labels and logprobs keep the checkpoint's declared order.

    Guards against a code-side label flip: the polarity is the checkpoint's,
    so an io.yaml declaring `["yes", "no"]` must read back in that order.
    """
    backend = OpenAIBackend(
        model_id="granite-switch",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
    )
    backend.add_adapter(
        _embedded_adapter_from_entry("hallucination_detection_probe", "probe"),
        config={
            **_PROBE_CONFIG,
            "transformations": [{"type": "first_token", "labels": ["yes", "no"]}],
        },
    )
    mock_create = AsyncMock(return_value=_probe_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    with (
        patch.object(
            OpenAIBackend,
            "_async_client",
            new_callable=PropertyMock,
            return_value=mock_client,
        ),
        patch.object(OpenAIBackend, "_vllm_label_token_ids", return_value=None),
    ):
        result = await asyncio.to_thread(
            call_intrinsic, "hallucination_detection_probe", _make_context(), backend
        )
    assert result["token"] == "yes"
    assert result["labels"] == ["yes", "no"]
    assert set(result["label_logprobs"]) == {"yes", "no"}


# ---------------------------------------------------------------------------
# Tool calls and tool_choice on the intrinsic path (issue #1874)
# ---------------------------------------------------------------------------


def _get_weather(city: str) -> str:
    """Get the weather for a city.

    Args:
        city: City name.
    """
    return "sunny"


async def _intrinsic_request_kwargs(
    ctx: ChatContext, model_options: dict | None = None, tool_calls: bool = False
) -> dict:
    """Run one intrinsic call against a mocked client and return its kwargs."""
    backend = _make_backend_with_adapter(_SIMPLE_CONFIG)
    mock_create = AsyncMock(return_value=_simple_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"),
            ctx,
            backend,
            strategy=None,
            model_options=model_options or {},
            tool_calls=tool_calls,
        )
        await mot.avalue()
    return dict(mock_create.call_args.kwargs)


def _tool_options() -> dict:
    from mellea.backends.tools import MelleaTool

    return {ModelOption.TOOLS: [MelleaTool.from_callable(_get_weather)]}


async def test_tool_call_history_reaches_request():
    tool_call = {
        "id": "w1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    ctx = (
        ChatContext()
        .add(Message("user", "What's the weather in Paris?"))
        .add(Message("assistant", "", tool_calls=[tool_call]))
        .add(Message("tool", "sunny", tool_call_id="w1"))
        .add(Message("assistant", "It is sunny."))
    )
    kwargs = await _intrinsic_request_kwargs(ctx)
    tool_turns = [m for m in kwargs["messages"] if m.get("tool_calls")]
    assert len(tool_turns) == 1
    assert tool_turns[0]["content"] is None
    assert tool_turns[0]["tool_calls"][0]["function"]["name"] == "get_weather"


async def test_no_tool_choice_sent_without_tools():
    # An explicit `"tool_choice": null` makes vLLM >= 0.23 reject any request
    # that also includes structured_outputs, so the key must be absent.
    kwargs = await _intrinsic_request_kwargs(_make_context())
    assert "tool_choice" not in kwargs


async def test_tool_choice_none_when_tools_declared():
    kwargs = await _intrinsic_request_kwargs(
        _make_context(), model_options=_tool_options(), tool_calls=True
    )
    assert kwargs["tools"]
    assert kwargs["tool_choice"] == "none"


async def test_caller_tool_choice_overrides_default():
    kwargs = await _intrinsic_request_kwargs(
        _make_context(),
        model_options={**_tool_options(), ModelOption.TOOL_CHOICE: "auto"},
        tool_calls=True,
    )
    assert kwargs["tool_choice"] == "auto"


async def test_tool_result_without_id_reaches_request():
    # A context from a backend whose tool calls carry no id (Hugging Face,
    # Ollama): the adapter-function call goes through (review of #1877).
    tool_call = {
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    ctx = (
        ChatContext()
        .add(Message("user", "What's the weather in Paris?"))
        .add(Message("assistant", "", tool_calls=[tool_call]))
        .add(Message("tool", "sunny"))
        .add(Message("assistant", "It is sunny."))
    )
    kwargs = await _intrinsic_request_kwargs(ctx)
    tool_turns = [m for m in kwargs["messages"] if m["role"] == "tool"]
    assert len(tool_turns) == 1 and "tool_call_id" not in tool_turns[0]


# ---------------------------------------------------------------------------
# Prompt fallback
# ---------------------------------------------------------------------------

_PROMPT_SCHEMA = {
    "type": "object",
    "properties": {"answerability": {"type": "string"}},
    "required": ["answerability"],
}

_PROMPT_CONFIG = {
    "model": None,
    "response_format": json.dumps(_PROMPT_SCHEMA),
    "transformations": None,
    "instruction": "Classify the last user question as answerable or unanswerable.",
    "parameters": {"max_completion_tokens": 64},
    "sentence_boundaries": None,
    "docs_as_message": "string",
}


def _prompt_adapter(name: str = "answerability") -> _AdapterCore:
    return _AdapterCore(
        identity=Identity(name=name, adapter_type="prompt", capability=name),
        io_contract=get_io_contract(name),
        weights=PromptBinding(
            name=name,
            repo_id="ibm-granite/granitelib-rag-r1.0",
            revision="abc123",
            target_model_name="any",
        ),
    )


def _plain_backend() -> OpenAIBackend:
    return OpenAIBackend(
        model_id="gpt-4o", api_key="fake-key", base_url="http://localhost:9999/v1"
    )


def _make_backend_with_prompt(config: dict = _PROMPT_CONFIG) -> OpenAIBackend:
    backend = _plain_backend()
    backend.add_adapter(_prompt_adapter(), config=deepcopy(config))
    return backend


async def _prompt_request_kwargs(
    backend: OpenAIBackend, ctx: ChatContext | None = None
) -> dict:
    mock_create = AsyncMock(return_value=_simple_chat_completion())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), ctx or _make_context(), backend, strategy=None
        )
        await mot.avalue()
    mock_create.assert_called_once()
    return dict(mock_create.call_args.kwargs)


def test_resolve_adapter_falls_back_to_prompt_when_model_is_not_switch(tmp_path):
    """A model with no embedded adapters (e.g. gpt-4o) resolves the catalog prompt."""
    io_yaml = tmp_path / "io.yaml"
    io_yaml.write_text(yaml.safe_dump(_PROMPT_CONFIG))
    backend = _plain_backend()
    with (
        patch(
            "mellea.backends.adapters.adapter._discover_embedded_adapters",
            side_effect=FileNotFoundError("adapter_index.json was not found"),
        ),
        patch(
            "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
            return_value=(io_yaml, True),
        ),
    ):
        adapter = backend.resolve_adapter("answerability")

    assert isinstance(adapter.weights, PromptBinding)
    assert adapter.weights.target_model_name == "any"
    assert backend.list_adapters() == ["answerability_prompt"]


@pytest.mark.parametrize(
    ("adapter_source", "error", "level"),
    [
        (None, FileNotFoundError("adapter_index.json was not found"), logging.DEBUG),
        (
            "/nonexistent/dir/typo",
            FileNotFoundError("adapter_index.json was not found"),
            logging.WARNING,
        ),
        (
            "my-org/granite-switch",
            _NoEmbeddedAdaptersError("my-org/granite-switch", "answerability", {}),
            logging.DEBUG,
        ),
    ],
)
def test_discovery_fallback_warns_only_for_explicit_adapter_source(
    tmp_path, caplog, adapter_source, error, level
):
    """Only a missing repo named by an explicit `adapter_source` warns."""
    io_yaml = tmp_path / "io.yaml"
    io_yaml.write_text(yaml.safe_dump(_PROMPT_CONFIG))
    backend = OpenAIBackend(
        model_id="gpt-4o",
        api_key="fake-key",
        base_url="http://localhost:9999/v1",
        adapter_source=adapter_source,
    )
    with (
        patch(
            "mellea.backends.adapters.adapter._discover_embedded_adapters",
            side_effect=error,
        ),
        patch(
            "mellea.formatters.granite.intrinsics.resolve_prompt_io_yaml",
            return_value=(io_yaml, True),
        ),
        caplog.at_level(logging.DEBUG, logger="mellea"),
    ):
        backend.resolve_adapter("answerability")

    [record] = [r for r in caplog.records if "No usable embedded adapter" in r.message]
    assert record.levelno == level


def test_add_adapter_prompt_self_fetches_config_when_none():
    backend = _plain_backend()
    with patch(
        "mellea.backends.openai._obtain_prompt_io_yaml_config",
        return_value=deepcopy(_PROMPT_CONFIG),
    ) as fetch:
        backend.add_adapter(_prompt_adapter())

    fetch.assert_called_once()
    assert backend._composed_adapter_configs["answerability_prompt"] == _PROMPT_CONFIG


def test_add_adapter_prompt_without_instruction_raises():
    backend = _plain_backend()
    with pytest.raises(ValueError, match="no usable 'instruction'"):
        backend.add_adapter(
            _prompt_adapter(), config={**_PROMPT_CONFIG, "instruction": None}
        )
    assert backend.list_adapters() == []


async def test_prompt_generation_runs_base_model_without_activation():
    backend = _make_backend_with_prompt()
    kwargs = await _prompt_request_kwargs(backend)

    assert kwargs["model"] == "gpt-4o"
    extra_body = kwargs.get("extra_body", {})
    assert "adapter_name" not in extra_body.get("chat_template_kwargs", {})
    assert kwargs["messages"][-1]["content"] == _PROMPT_CONFIG["instruction"]
    assert kwargs["response_format"]["json_schema"]["schema"] == _PROMPT_SCHEMA


@pytest.mark.parametrize("vllm", [True, False])
async def test_prompt_generation_sends_structured_outputs_only_to_vllm(vllm):
    backend = _make_backend_with_prompt()
    backend._use_structured_output_for_raw = vllm
    kwargs = await _prompt_request_kwargs(backend)

    assert ("structured_outputs" in kwargs.get("extra_body", {})) is vllm
    assert kwargs["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("with_docs", [True, False])
async def test_prompt_generation_moves_documents_into_messages(with_docs):
    """A prompt with `docs_as_message` unset sends documents in the messages."""
    backend = _make_backend_with_prompt({**_PROMPT_CONFIG, "docs_as_message": None})
    backend._use_structured_output_for_raw = False
    documents = [Document("The square root of 4 is 2.")] if with_docs else None
    ctx = ChatContext().add(
        Message("user", "What is the square root of 4?", documents=documents)
    )
    kwargs = await _prompt_request_kwargs(backend, ctx)

    extra_body = kwargs.get("extra_body", {})
    assert "documents" not in extra_body
    assert "chat_template_kwargs" not in extra_body
    if with_docs:
        assert "The square root of 4 is 2." in kwargs["messages"][0]["content"]
        assert kwargs["messages"][0]["role"] == "user"
    else:
        assert kwargs["messages"][0]["content"] == "What is the square root of 4?"


async def test_prompt_decoding_document_sentences_without_documents():
    """With no documents, decoding does not read the question as the documents JSON."""
    config = {
        **_PROMPT_CONFIG,
        "response_format": None,
        "docs_as_message": None,
        "sentence_boundaries": {"documents": "c"},
        "transformations": [
            {
                "type": "decode_sentences",
                "input_path": [None, "c"],
                "source": ["documents"],
                "output_names": {"text": "citation_text"},
            }
        ],
    }
    backend = _make_backend_with_prompt(config)
    backend._use_structured_output_for_raw = False
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=_simple_chat_completion("[]")
    )
    with patch.object(
        OpenAIBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=mock_client,
    ):
        mot, _ = await mfuncs.aact(
            Intrinsic("answerability"), _make_context(), backend, strategy=None
        )
        assert json.loads(await mot.avalue()) == []


async def test_prompt_generation_fires_invocation_complete():
    pytest.importorskip("cpex", reason="cpex not installed — install mellea[hooks]")
    backend = _make_backend_with_prompt()
    with (
        patch("mellea.backends.adapters._core.has_plugins", return_value=True),
        patch(
            "mellea.backends.adapters._core.invoke_hook", new_callable=AsyncMock
        ) as mock_invoke,
    ):
        await _prompt_request_kwargs(backend)

    payloads = [
        call.args[1]
        for call in mock_invoke.call_args_list
        if call.args[0] is HookType.ADAPTER_FUNCTION_INVOCATION_COMPLETE
    ]
    assert len(payloads) == 1
    assert payloads[0].binding_type == "prompt"
    assert payloads[0].outcome == "success"
