# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discovery of a decision adapter whose checkpoint carries `decision_specs`.

Checkpoints here are synthetic: a model directory with an adapter index, an
io.yaml, a `config.json` and a chat template.
"""

import json
import logging
import pathlib

import pytest
import yaml

from mellea.backends.adapters.adapter import (
    _apply_carried_decider_config,
    _discover_embedded_adapters,
)
from mellea.formatters.granite.base.types import ChatCompletion
from mellea.formatters.granite.intrinsics.input import IntrinsicsRewriter

_REFERENCE = json.loads(
    (
        pathlib.Path(__file__).parents[2]
        / "formatters"
        / "granite"
        / "testdata"
        / "decision_spec_reference.json"
    ).read_text()
)

_PUBLISHED = {
    "name": "decision",
    "model": None,
    "response_format": None,
    "transformations": None,
    "instruction": None,
    "parameters": {"max_completion_tokens": 1, "temperature": 0.0},
    "sentence_boundaries": None,
}

_INDEX = {
    "model_info": {"num_adapters": 1, "base_model": "test"},
    "adapters": [
        {
            "adapter_index": 1,
            "adapter_name": "decision",
            "technology": "alora",
            "control_token": {"token": "<|decision|>", "id": 100353},
            "io_config": "io_configs/decision/io.yaml",
        }
    ],
}

_HEADER_TEMPLATE = """{%- set adapter_map = {
    'decision': {'token': '<|decision|>', 'type': 'alora', 'invocation_text': '<|start_of_role|>user<|end_of_role|>', 'invocation_drop_chars': 17, 'invocation_site': 'role_header'}
} -%}"""

_MARKER_TEMPLATE = """{%- set adapter_map = {
    'decision': {'token': '<|decision|>', 'type': 'alora', 'invocation_text': '### SYNTH', 'invocation_drop_chars': 3}
} -%}"""


def _model_dir(
    path: pathlib.Path,
    *,
    specs: dict | None,
    template: str | None,
    published_decision_block: bool = False,
) -> pathlib.Path:
    (path / "adapter_index.json").write_text(json.dumps(_INDEX))
    io_dir = path / "io_configs" / "decision"
    io_dir.mkdir(parents=True)
    io: dict[str, object] = dict(_PUBLISHED)
    if published_decision_block:
        io["decision"] = {"messages": [{"role": "user", "content": "{options}"}]}
    (io_dir / "io.yaml").write_text(yaml.dump(io))
    config: dict = {"model_type": "synthetic"}
    if specs is not None:
        config["decision_adapter"] = "decision"
        config["decision_specs"] = specs
    (path / "config.json").write_text(json.dumps(config))
    if template is not None:
        (path / "chat_template.jinja").write_text(template)
    return path


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


class TestHeaderTriggeredAdapter:
    @pytest.fixture
    def model_dir(self, tmp_path):
        return _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["header"]},
            template=_HEADER_TEMPLATE,
            published_decision_block=True,
        )

    def test_registers_without_warning(self, model_dir, caplog):
        with caplog.at_level(logging.WARNING):
            discovered, skipped = _discover_embedded_adapters(str(model_dir))
        assert skipped == {}
        assert len(discovered) == 1
        assert _warnings(caplog) == []

    def test_no_marker_is_required_of_the_prompt(self, model_dir):
        ((_, config),) = _discover_embedded_adapters(str(model_dir))[0]
        assert config["invocation_text"] is None
        rewriter = IntrinsicsRewriter(config_dict=config)
        out = rewriter.transform(
            ChatCompletion(messages=[]),
            state="s",
            question="q",
            options=[("yes", None), ("no", None)],
            question_type="noul",
        )
        assert [m.role for m in out.messages] == ["user", "user"]

    def test_published_decision_block_does_not_break_loading(self, model_dir):
        ((_, config),) = _discover_embedded_adapters(str(model_dir))[0]
        assert "decision" not in config
        assert config["decision_spec"]["messages"][0]["content"] == "State:\n{state}"


_BROKEN_HEADER_TEMPLATES = {
    "no_template": None,
    "no_decision_entry": "{%- set adapter_map = {'other': {'token': '<|other|>'}} -%}",
    "marker_style_entry": _MARKER_TEMPLATE,
    "unparsable": "{%- set adapter_map = { -%} {% if %}",
    "no_adapter_map": "{%- set something_else = 1 -%}",
    "wrong_site": _HEADER_TEMPLATE.replace(
        "'invocation_site': 'role_header'", "'invocation_site': 'assistant_header'"
    ),
    "no_site": _HEADER_TEMPLATE.replace(", 'invocation_site': 'role_header'", ""),
    "wrong_invocation_text": _HEADER_TEMPLATE.replace(
        "<|start_of_role|>user<|end_of_role|>",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    "wrong_token": _HEADER_TEMPLATE.replace("<|decision|>", "<|other|>"),
}


class TestHeaderTemplateIsVerified:
    """An empty marker only skips the check when the template is a real header trigger."""

    @pytest.mark.parametrize("broken", sorted(_BROKEN_HEADER_TEMPLATES))
    def test_broken_template_still_warns(self, tmp_path, caplog, broken):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["header"]},
            template=_BROKEN_HEADER_TEMPLATES[broken],
        )
        with caplog.at_level(logging.WARNING):
            discovered, skipped = _discover_embedded_adapters(str(tmp_path))
        assert len(discovered) == 1 and skipped == {}
        assert _warnings(caplog), f"no warning for {broken}"

    def test_correct_header_template_is_silent(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["header"]},
            template=_HEADER_TEMPLATE,
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert _warnings(caplog) == []


class TestMarkerSpec:
    def test_matching_template_no_warning(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_MARKER_TEMPLATE,
        )
        with caplog.at_level(logging.WARNING):
            discovered, _ = _discover_embedded_adapters(str(tmp_path))
        assert discovered[0][1]["invocation_text"] == "### SYNTH"
        assert _warnings(caplog) == []

    def test_mismatching_template_still_warns(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_HEADER_TEMPLATE,
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("silently run on the base model" in w for w in _warnings(caplog))


class TestFallbackIsLogged:
    """Using the carried config is never silent."""

    @pytest.mark.parametrize(
        ("specs", "has_config", "expect"),
        [
            (None, False, "no config.json"),
            (None, True, "no decision_specs"),
            ({"other": {}}, True, "no decision_specs entry"),
        ],
    )
    def test_reason_is_logged_once(self, tmp_path, caplog, specs, has_config, expect):
        _model_dir(tmp_path, specs=specs, template=_MARKER_TEMPLATE)
        if not has_config:
            (tmp_path / "config.json").unlink()
        with caplog.at_level(logging.INFO, logger="mellea"):
            _discover_embedded_adapters(str(tmp_path))
            _discover_embedded_adapters(str(tmp_path))
        logged = [
            r.getMessage()
            for r in caplog.records
            if "carried decider" in r.getMessage()
        ]
        assert len(logged) == 1 and expect in logged[0]


class TestFallback:
    @pytest.mark.parametrize("specs", [None, {}, {"other": {}}])
    def test_without_a_decision_spec_the_carried_config_applies(self, tmp_path, specs):
        _model_dir(tmp_path, specs=specs, template=_MARKER_TEMPLATE)
        discovered, skipped = _discover_embedded_adapters(str(tmp_path))
        expected, _ = _apply_carried_decider_config("decision", dict(_PUBLISHED))
        assert skipped == {}
        assert discovered[0][1] == expected

    def test_an_invalid_spec_fails_loudly(self, tmp_path):
        bad = dict(_REFERENCE["specs"]["header"], option_line="{label}")
        _model_dir(tmp_path, specs={"decision": bad}, template=_HEADER_TEMPLATE)
        with pytest.raises(ValueError, match="decision_specs"):
            _discover_embedded_adapters(str(tmp_path))


class TestHubSource:
    """A Hub repo ID reads config.json through `hf_hub_download`."""

    @pytest.fixture
    def hub(self, tmp_path, monkeypatch):
        import huggingface_hub

        from mellea.backends.adapters import adapter as adapter_module

        model_dir = _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["header"]},
            template=_HEADER_TEMPLATE,
        )
        local = adapter_module._embedded_adapters_from_model_directory(model_dir)
        monkeypatch.setattr(
            adapter_module, "_embedded_adapters_from_source", lambda *a, **k: local
        )
        return huggingface_hub, model_dir, monkeypatch

    def test_spec_is_read_from_the_downloaded_config(self, hub):
        huggingface_hub, model_dir, monkeypatch = hub
        requested: list[str] = []

        def download(*, repo_id, filename, **_):
            requested.append(filename)
            return str(model_dir / filename)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
        discovered, _ = _discover_embedded_adapters("org/synthetic-switch")
        assert "config.json" in requested
        assert discovered[0][1]["invocation_text"] is None

    def test_missing_config_json_keeps_the_carried_config(self, hub):
        huggingface_hub, _, monkeypatch = hub
        from huggingface_hub.errors import EntryNotFoundError

        def download(*, repo_id, filename, **_):
            raise EntryNotFoundError(f"{filename} not found")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
        discovered, _ = _discover_embedded_adapters("org/synthetic-switch")
        assert discovered[0][1]["invocation_text"] == "### DECISION"
