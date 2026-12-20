# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the availability-aware fallback chain walk.

Exercises `_register_available_composed_adapter` in isolation: the
`obtain_io_yaml` / `resolve_prompt_io_yaml` boundary is patched and `add_adapter`
is mocked, so each test asserts exactly what the walk registers for a given rung
of the chain, with no network, weights lifecycle, or model load.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
import yaml

from mellea.backends.adapters._core import LocalFileBinding, PromptBinding
from mellea.backends.adapters.adapter import _register_available_composed_adapter
from mellea.backends.adapters.catalog import AdapterType, fetch_intrinsic_metadata
from mellea.formatters.granite.intrinsics import AdapterNotFoundError

_ANSWERABILITY_META = fetch_intrinsic_metadata("answerability")
_CONTEXT_ATTR_META = fetch_intrinsic_metadata(
    "context-attribution"
)  # catalogue (LORA,)-only
_BASE_MODEL = "granite-4.2-8b"
_INTRINSICS_MOD = "mellea.formatters.granite.intrinsics"


_IO_YAML_CONFIG = {"model": None, "response_format": "{}", "transformations": None}


def _write_io_yaml(tmp_path):
    p = tmp_path / "io.yaml"
    p.write_text(
        yaml.safe_dump({**_IO_YAML_CONFIG, "instruction": "Answer the question."})
    )
    return p


def _obtain_io_yaml_stub(*, alora_found: bool, lora_found: bool):
    """Build a stub `obtain_io_yaml`; `alora_found`/`lora_found` pick which types resolve.

    A found type returns a path; the rest raise `AdapterNotFoundError` — the
    not-found signal the walk advances on.
    """

    def stub(*args, **kwargs):
        adapter_type = kwargs.get("adapter_type", "lora")
        if adapter_type == "alora" and alora_found:
            return "/cache/alora/io.yaml"
        if adapter_type == "lora" and lora_found:
            return "/cache/lora/io.yaml"
        raise AdapterNotFoundError("not found")

    return stub


def test_alora_found_registers_local_file_binding():
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=True, lora_found=True),
        ),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml") as mock_prompt,
    ):
        self_mock = MagicMock()
        _register_available_composed_adapter(
            self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
        )
    self_mock.add_adapter.assert_called_once()
    adapter = self_mock.add_adapter.call_args.args[0]
    assert isinstance(adapter.weights, LocalFileBinding)
    assert adapter.weights.adapter_type is AdapterType.ALORA
    assert adapter.identity.adapter_type == "alora"
    # aLoRA won, so the prompt rungs are never probed.
    mock_prompt.assert_not_called()


def test_lora_found_when_no_alora():
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=False, lora_found=True),
        ),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml") as mock_prompt,
    ):
        self_mock = MagicMock()
        _register_available_composed_adapter(
            self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
        )
    self_mock.add_adapter.assert_called_once()
    adapter = self_mock.add_adapter.call_args.args[0]
    assert isinstance(adapter.weights, LocalFileBinding)
    assert adapter.weights.adapter_type is AdapterType.LORA
    mock_prompt.assert_not_called()


def test_lora_only_catalogue_entry_skips_alora_probe():
    """A `(LORA,)`-only catalogue entry never probes or registers an aLoRA, even
    when one would resolve on the Hub — a stray `alora/` dir can't win a denied type.
    """
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=True, lora_found=True),
        ) as mock_obtain,
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml") as mock_prompt,
    ):
        self_mock = MagicMock()
        _register_available_composed_adapter(
            self_mock, "context-attribution", _BASE_MODEL, _CONTEXT_ATTR_META
        )
    self_mock.add_adapter.assert_called_once()
    adapter = self_mock.add_adapter.call_args.args[0]
    assert adapter.weights.adapter_type is AdapterType.LORA
    # aLoRA is absent from the catalogue entry, so its rung is skipped outright —
    # the probe is never attempted, not merely missed.
    probed_types = {c.kwargs["adapter_type"] for c in mock_obtain.call_args_list}
    assert probed_types == {"lora"}
    mock_prompt.assert_not_called()


def test_model_specific_prompt_when_no_trained_adapter(tmp_path, caplog):
    io_yaml = _write_io_yaml(tmp_path)
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=False, lora_found=False),
        ),
        patch(
            f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml", return_value=(io_yaml, False)
        ),
    ):
        with caplog.at_level(logging.WARNING, logger="mellea"):
            self_mock = MagicMock()
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    self_mock.add_adapter.assert_called_once()
    adapter = self_mock.add_adapter.call_args.args[0]
    assert isinstance(adapter.weights, PromptBinding)
    assert adapter.weights.target_model_name == _BASE_MODEL
    assert adapter.identity.adapter_type == "prompt"
    # The parsed io.yaml is handed to add_adapter as config=.
    assert (
        self_mock.add_adapter.call_args.kwargs["config"]["instruction"]
        == "Answer the question."
    )
    # No "any" warning for a model-specific prompt.
    assert not any("model-agnostic 'any'" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "config",
    [_IO_YAML_CONFIG, {**_IO_YAML_CONFIG, "instruction": "   "}],
    ids=["missing", "empty"],
)
def test_prompt_without_usable_instruction_raises(tmp_path, config):
    """A prompt io.yaml whose 'instruction' is missing or empty fails loudly."""
    p = tmp_path / "io.yaml"
    p.write_text(yaml.safe_dump(config))
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=False, lora_found=False),
        ),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml", return_value=(p, False)),
    ):
        self_mock = MagicMock()
        with pytest.raises(ValueError, match="instruction") as exc_info:
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    # A real failure, not the not-found signal the walk swallows — and nothing registered.
    assert not isinstance(exc_info.value, AdapterNotFoundError)
    self_mock.add_adapter.assert_not_called()


def test_any_prompt_warns_and_registers_any_binding(tmp_path, caplog):
    io_yaml = _write_io_yaml(tmp_path)
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=False, lora_found=False),
        ),
        patch(
            f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml", return_value=(io_yaml, True)
        ),
    ):
        with caplog.at_level(logging.WARNING, logger="mellea"):
            self_mock = MagicMock()
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    self_mock.add_adapter.assert_called_once()
    adapter = self_mock.add_adapter.call_args.args[0]
    assert isinstance(adapter.weights, PromptBinding)
    assert adapter.weights.target_model_name == "any"
    assert any("model-agnostic 'any'" in r.message for r in caplog.records)


def test_hard_error_aborts_without_fallthrough():
    # A non-ValueError on the first (aLoRA) probe must propagate, not advance to
    # LoRA / prompt rungs.
    def fail(*args, **kwargs):
        raise RuntimeError("network down")

    with (
        patch(f"{_INTRINSICS_MOD}.obtain_io_yaml", side_effect=fail),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml") as mock_prompt,
    ):
        self_mock = MagicMock()
        with pytest.raises(RuntimeError):
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    mock_prompt.assert_not_called()
    self_mock.add_adapter.assert_not_called()


def test_plain_value_error_from_probe_propagates():
    """A plain `ValueError` (not `AdapterNotFoundError`) from a probe propagates —
    the walk advances only on the `AdapterNotFoundError` subclass, never a sibling.
    """

    def boom(*args, **kwargs):
        raise ValueError("malformed")

    with (
        patch(f"{_INTRINSICS_MOD}.obtain_io_yaml", side_effect=boom),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml") as mock_prompt,
    ):
        self_mock = MagicMock()
        with pytest.raises(ValueError) as exc:
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    assert not isinstance(exc.value, AdapterNotFoundError)
    assert str(exc.value) == "malformed"
    mock_prompt.assert_not_called()
    self_mock.add_adapter.assert_not_called()


def test_nothing_found_raises_value_error():
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(alora_found=False, lora_found=False),
        ),
        patch(
            f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml",
            side_effect=AdapterNotFoundError("not found"),
        ),
    ):
        self_mock = MagicMock()
        with pytest.raises(
            ValueError, match=r"Could not resolve an adapter .* or prompt fallback"
        ):
            _register_available_composed_adapter(
                self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META
            )
    self_mock.add_adapter.assert_not_called()


# --- adapter_types filter ------------------------------------------------------


def _walk(allowed, *, alora_found=True, lora_found=True, prompt=None):
    """Run the walk for answerability with `allowed`; return (self_mock, prompt_mock)."""
    prompt_kwargs = (
        {"return_value": prompt}
        if prompt is not None
        else {"side_effect": AdapterNotFoundError("not found")}
    )
    with (
        patch(
            f"{_INTRINSICS_MOD}.obtain_io_yaml",
            side_effect=_obtain_io_yaml_stub(
                alora_found=alora_found, lora_found=lora_found
            ),
        ),
        patch(f"{_INTRINSICS_MOD}.resolve_prompt_io_yaml", **prompt_kwargs) as mp,
    ):
        self_mock = MagicMock()
        _register_available_composed_adapter(
            self_mock, "answerability", _BASE_MODEL, _ANSWERABILITY_META, allowed
        )
    return self_mock, mp


def test_filter_skips_alora_rung_even_when_it_exists():
    self_mock, _ = _walk(frozenset({"lora"}))
    assert self_mock.add_adapter.call_args.args[0].identity.adapter_type == "lora"


@pytest.mark.parametrize(
    "allowed", [frozenset({"alora", "lora"}), frozenset({"lora", "alora"})]
)
def test_filter_order_does_not_change_priority(allowed):
    self_mock, _ = _walk(allowed)
    assert self_mock.add_adapter.call_args.args[0].identity.adapter_type == "alora"


def test_filter_without_prompt_never_reaches_the_prompt_rung():
    with pytest.raises(AdapterNotFoundError, match=r"of type \('alora', 'lora'\)"):
        _walk(frozenset({"alora", "lora"}), alora_found=False, lora_found=False)


def test_filter_prompt_only_skips_trained_rungs(tmp_path):
    self_mock, _ = _walk(
        frozenset({"prompt"}), prompt=(_write_io_yaml(tmp_path), False)
    )
    adapter = self_mock.add_adapter.call_args.args[0]
    assert isinstance(adapter.weights, PromptBinding)


def test_filter_names_itself_when_nothing_allowed_exists():
    with pytest.raises(AdapterNotFoundError, match=r"of type \('lora', 'prompt'\)"):
        _walk(frozenset({"lora", "prompt"}), lora_found=False)


class TestFilterHelpers:
    def test_none_allows_everything(self):
        from mellea.backends.adapters.adapter import _normalize_adapter_type_filter

        assert _normalize_adapter_type_filter(None) is None

    def test_tuple_becomes_type_strings(self):
        from mellea.backends.adapters.adapter import _normalize_adapter_type_filter

        assert _normalize_adapter_type_filter(
            (AdapterType.LORA, AdapterType.PROMPT)
        ) == frozenset({"lora", "prompt"})

    def test_empty_tuple_raises(self):
        from mellea.backends.adapters.adapter import _normalize_adapter_type_filter

        with pytest.raises(ValueError, match="at least one adapter type"):
            _normalize_adapter_type_filter(())

    def _registered(self, adapter_type="alora"):
        from mellea.backends.adapters import Adapter, Identity
        from mellea.backends.adapters.io_contracts import get_io_contract

        return Adapter(
            identity=Identity(name="answerability", adapter_type=adapter_type),
            io_contract=get_io_contract("answerability"),
            weights=LocalFileBinding(
                name="answerability",
                adapter_type=AdapterType(adapter_type),
                repo_id="r",
                revision="main",
            ),
        )

    @pytest.mark.parametrize("allowed", [None, frozenset({"alora"})])
    def test_validate_registered_type_returns_allowed(self, allowed):
        from mellea.backends.adapters import AdapterMixin
        from mellea.backends.adapters.adapter import _validate_registered_type

        found = self._registered()
        backend = MagicMock(spec=AdapterMixin)
        assert (
            _validate_registered_type(backend, "answerability", found, allowed) is found
        )

    def test_validate_registered_type_conflict_raises_with_release_hint(self):
        from mellea.backends.adapters import AdapterMixin
        from mellea.backends.adapters.adapter import _validate_registered_type

        backend = MagicMock(spec=AdapterMixin)
        with pytest.raises(ValueError, match=r"excludes.*release\(\)"):
            _validate_registered_type(
                backend, "answerability", self._registered(), frozenset({"lora"})
            )
