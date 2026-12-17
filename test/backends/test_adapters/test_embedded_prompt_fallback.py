# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the prompt fallback in `resolve_adapter`'s embedded branch.

Covers the OpenAI backend and LocalHF with `load_embedded_adapters=True`, which
share that branch. Discovery and the prompt walk are patched, so each test
asserts only which discovery outcomes fall back to a prompt and which surface.
"""

import contextlib
import sys
from unittest.mock import MagicMock, patch

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HFValidationError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from mellea.backends.adapters.adapter import (
    AdapterMixin,
    _embedded_adapter_from_entry,
    _means_no_embedded_adapter,
    _NoEmbeddedAdaptersError,
)
from mellea.backends.adapters.catalog import AdapterType
from mellea.formatters.granite.intrinsics import AdapterNotFoundError

_ADAPTER_MOD = "mellea.backends.adapters.adapter"


def _hub_error(cls: type, message: str) -> Exception:
    request = httpx.Request("GET", "https://huggingface.co/api/models/x")
    return cls(message, response=httpx.Response(404, request=request))


def _permission_error_from(cause: Exception) -> PermissionError:
    """A `PermissionError` chained from `cause`, as `_embedded_adapters_from_hub` raises it."""
    try:
        raise PermissionError("Could not access 'x' on Hugging Face Hub.") from cause
    except PermissionError as e:
        return e


def _backend() -> tuple[MagicMock, MagicMock]:
    """A spec-less embedded backend whose resolve finds the adapter once registered."""
    backend = MagicMock()
    backend.base_model_name = "granite-4.2-8b"
    backend._adapter_resolve_lock.return_value = contextlib.nullcontext()
    backend._uses_embedded_adapters = True
    backend._adapter_source = "some-org/some-model"
    backend._adapter_revision = "main"
    backend._adapter_skip_reasons = {}
    registered = MagicMock()
    registered.identity.adapter_type = "prompt"
    backend._find_adapter.side_effect = [None, None, registered]
    return backend, registered


_MISSES = [
    pytest.param(
        FileNotFoundError("adapter_index.json was not found"), id="not-switch"
    ),
    pytest.param(
        _NoEmbeddedAdaptersError("some-org/some-model", "answerability", {}),
        id="capability-not-embedded",
    ),
    pytest.param(
        _permission_error_from(_hub_error(RepositoryNotFoundError, "not found")),
        id="repo-not-found",
    ),
    pytest.param(HFValidationError("bad repo id"), id="not-a-repo-id"),
]

_ERRORS = [
    pytest.param(LocalEntryNotFoundError("offline"), id="offline"),
    pytest.param(
        _permission_error_from(_hub_error(GatedRepoError, "gated")), id="gated"
    ),
    pytest.param(ValueError("io.yaml for adapter function not found"), id="broken"),
]


@pytest.mark.parametrize("miss", _MISSES)
def test_discovery_miss_falls_back_to_prompt(miss):
    backend, registered = _backend()
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", side_effect=miss),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
    ):
        assert AdapterMixin.resolve_adapter(backend, "answerability") is registered

    walk.assert_called_once()
    assert walk.call_args.args[1:3] == ("answerability", "granite-4.2-8b")
    assert walk.call_args.args[4] == frozenset({"prompt"})


@pytest.mark.parametrize("error", _ERRORS)
def test_discovery_error_propagates_without_fallback(error):
    backend, _ = _backend()
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", side_effect=error),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
        pytest.raises(type(error)) as raised,
    ):
        AdapterMixin.resolve_adapter(backend, "answerability")

    assert raised.value is error
    walk.assert_not_called()


def test_without_huggingface_hub_only_a_missing_index_means_no_adapter():
    """Without huggingface_hub only a local directory can be read."""
    with patch.dict(sys.modules, {"huggingface_hub.errors": None}):
        assert _means_no_embedded_adapter(FileNotFoundError("no adapter_index.json"))
        assert not _means_no_embedded_adapter(ValueError("broken io.yaml"))


def test_no_prompt_published_keeps_the_discovery_reason():
    backend, _ = _backend()
    miss = FileNotFoundError("adapter_index.json was not found; hf auth login")
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", side_effect=miss),
        patch(
            f"{_ADAPTER_MOD}._register_available_composed_adapter",
            side_effect=AdapterNotFoundError("no prompt"),
        ),
        pytest.raises(AdapterNotFoundError, match="hf auth login") as raised,
    ):
        AdapterMixin.resolve_adapter(backend, "answerability")

    assert "No prompt fallback" in str(raised.value)
    assert raised.value.__cause__ is miss


def test_uncatalogued_capability_raises_the_discovery_miss():
    """Only a catalogued capability can have a catalog prompt."""
    backend, _ = _backend()
    miss = _NoEmbeddedAdaptersError("some-org/some-model", "my_custom_adapter", {})
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", side_effect=miss),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
        pytest.raises(_NoEmbeddedAdaptersError),
    ):
        AdapterMixin.resolve_adapter(backend, "my_custom_adapter")

    walk.assert_not_called()


def test_invalid_served_adapter_does_not_fall_back():
    """A served adapter dropped for an invalid decider config surfaces its reason."""
    backend, _ = _backend()
    backend._find_adapter.side_effect = None
    backend._find_adapter.return_value = None
    with (
        patch(
            f"{_ADAPTER_MOD}._discover_embedded_adapters",
            return_value=([], {"answerability": "invalid decider config"}),
        ),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
        pytest.raises(KeyError, match="invalid decider config"),
    ):
        AdapterMixin.resolve_adapter(backend, "answerability")

    walk.assert_not_called()


def test_filter_without_prompt_keeps_the_discovery_error():
    backend, _ = _backend()
    miss = FileNotFoundError("adapter_index.json was not found")
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", side_effect=miss),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
        pytest.raises(FileNotFoundError),
    ):
        AdapterMixin.resolve_adapter(
            backend, "answerability", adapter_types=(AdapterType.ALORA,)
        )

    walk.assert_not_called()


def test_filter_prompt_only_skips_discovery():
    backend, registered = _backend()
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters") as discover,
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
    ):
        resolved = AdapterMixin.resolve_adapter(
            backend, "answerability", adapter_types=(AdapterType.PROMPT,)
        )

    assert resolved is registered
    discover.assert_not_called()
    walk.assert_called_once()


def test_filter_prompt_only_without_prompt_raises_the_walk_error():
    """With no discovery to explain the miss, the walk's own error is raised as is."""
    backend, _ = _backend()
    walk_error = AdapterNotFoundError("no prompt")
    with (
        patch(
            f"{_ADAPTER_MOD}._register_available_composed_adapter",
            side_effect=walk_error,
        ),
        pytest.raises(AdapterNotFoundError) as raised,
    ):
        AdapterMixin.resolve_adapter(
            backend, "answerability", adapter_types=(AdapterType.PROMPT,)
        )

    assert raised.value is walk_error


def test_filtered_out_served_adapter_falls_back_to_prompt():
    """An aLoRA-only Switch model with a (LORA, PROMPT) filter uses the prompt."""
    backend, registered = _backend()
    served = [
        (_embedded_adapter_from_entry("answerability", "alora"), {"instruction": "x"})
    ]
    with (
        patch(f"{_ADAPTER_MOD}._discover_embedded_adapters", return_value=(served, {})),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
    ):
        resolved = AdapterMixin.resolve_adapter(
            backend,
            "answerability",
            adapter_types=(AdapterType.LORA, AdapterType.PROMPT),
        )

    assert resolved is registered
    walk.assert_called_once()
    backend.add_adapter.assert_not_called()


def test_served_adapter_wins_over_prompt():
    backend, _ = _backend()
    served_adapter = _embedded_adapter_from_entry("answerability", "alora")
    registered = MagicMock()
    registered.identity.adapter_type = "alora"
    backend._find_adapter.side_effect = [None, None, registered]
    with (
        patch(
            f"{_ADAPTER_MOD}._discover_embedded_adapters",
            return_value=([(served_adapter, {"instruction": "x"})], {}),
        ),
        patch(f"{_ADAPTER_MOD}._register_available_composed_adapter") as walk,
    ):
        assert AdapterMixin.resolve_adapter(backend, "answerability") is registered

    walk.assert_not_called()
    backend.add_adapter.assert_called_once()
