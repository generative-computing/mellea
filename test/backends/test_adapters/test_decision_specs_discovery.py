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
    index: dict | None = None,
    specs: dict | None,
    template: str | None,
    published_decision_block: bool = False,
) -> pathlib.Path:
    (path / "adapter_index.json").write_text(json.dumps(index or _INDEX))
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
            template=_template(_ACTIVATIONS["user_header"][1]),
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


_TEMPLATE_BODY = """{%- set adapter_map = ENTRY_MAP -%}
{%- set e = adapter_map.get(adapter_name) if adapter_name is defined else none -%}
{%- set ns = namespace(body='', placed=false) -%}
{%- if e and e.type == 'lora' -%}{%- set ns.body = e.token -%}{%- endif -%}
{%- for m in messages -%}
{%- set content = m.content -%}
{%- if e and e.type == 'alora' and e.get('invocation_site') != 'role_header' and loop.last -%}
{%- set parts = content.rsplit(e.invocation_text, 1) -%}
{%- if parts | length > 1 -%}{%- set content = parts[0] ~ e.token ~ e.invocation_text[e.invocation_drop_chars:] ~ parts[1] -%}{%- set ns.placed = true -%}{%- endif -%}
{%- endif -%}
{%- set ns.body = ns.body ~ '<|start_of_role|>' ~ m.role ~ '<|end_of_role|>' ~ content ~ '<|end_of_text|>' -%}
{%- endfor -%}
{%- if e and e.type == 'alora' and e.get('invocation_site') != 'role_header' and not ns.placed -%}{%- set ns.body = ns.body ~ e.token -%}{%- endif -%}
{%- if add_generation_prompt -%}
{%- set ns.body = ns.body ~ '<|start_of_role|>assistant<|end_of_role|>' -%}
{%- if e and e.type == 'sr' -%}{%- set ns.body = ns.body ~ e.token -%}{%- endif -%}
{%- endif -%}
{%- if e and e.type == 'alora' and e.get('invocation_site') == 'role_header' -%}
{%- set parts = ns.body.rsplit(e.invocation_text, 1) -%}
{%- if parts | length > 1 -%}{%- set ns.body = parts[0] ~ e.token ~ e.invocation_text[e.invocation_drop_chars:] ~ parts[1] -%}{%- endif -%}
{%- endif -%}
{{- ns.body -}}"""
"""A synthetic chat template that places an adapter's control token the way Granite
Switch's does: a LoRA at the start, an aLoRA at its invocation text (inside the last
turn, or at a role header; when the text is missing the token lands at the very end
of the conversation, as in the real template), a Shadow Residual after the generation
prompt."""

_USER_HEADER = "<|start_of_role|>user<|end_of_role|>"
_ASSISTANT_HEADER = "<|start_of_role|>assistant<|end_of_role|>"


def _template(entry: str | None) -> str:
    """The synthetic template with this `adapter_map` entry for `decision`."""
    entry_map = "{}" if entry is None else "{'decision': " + entry + "}"
    return _TEMPLATE_BODY.replace("ENTRY_MAP", entry_map)


def _alora(text: str, *, site: str | None = None, drop: int = 3) -> str:
    site_part = f", 'invocation_site': '{site}'" if site else ""
    return (
        "{'token': '<|decision|>', 'type': 'alora', "
        f"'invocation_text': '{text}', 'invocation_drop_chars': {drop}{site_part}}}"
    )


_LORA = "{'token': '<|decision|>', 'type': 'lora'}"
_SR = "{'token': '<|decision|>', 'type': 'sr'}"

_HEADER_SPEC = _REFERENCE["specs"]["header"]
# activation -> (spec, entry that activates it, entries that would not)
_ACTIVATIONS = {
    "marker": (
        _REFERENCE["specs"]["marker"],
        _alora("### SYNTH"),
        [None, _alora("### OTHER"), _alora("### SYNTH").replace("decision", "x")],
    ),
    "start": (
        dict(_HEADER_SPEC, activation="start"),
        _LORA,
        [None, _LORA.replace("decision", "x")],
    ),
    "user_header": (
        _HEADER_SPEC,
        _alora(_USER_HEADER, site="role_header", drop=17),
        [
            None,
            _alora("<|start_of_role|>tool<|end_of_role|>", site="role_header", drop=17),
            _alora(_USER_HEADER, site="role_header", drop=17).replace("decision", "x"),
        ],
    ),
    "assistant_header": (
        _HEADER_SPEC,
        _alora(_ASSISTANT_HEADER, site="role_header", drop=17),
        [None, _alora("<|start_of_role|>tool<|end_of_role|>", site="role_header")],
    ),
    "shadow_residual": (_HEADER_SPEC, _SR, [None, _LORA.replace("lora", "other")]),
}


class TestActivationIsProbed:
    """The chat template is rendered and must place the control token for the activation."""

    @pytest.mark.parametrize("kind", sorted(_ACTIVATIONS))
    def test_correct_template_is_silent(self, tmp_path, caplog, kind):
        spec, entry, _ = _ACTIVATIONS[kind]
        _model_dir(tmp_path, specs={"decision": spec}, template=_template(entry))
        with caplog.at_level(logging.WARNING):
            discovered, skipped = _discover_embedded_adapters(str(tmp_path))
        assert len(discovered) == 1 and skipped == {}
        assert _warnings(caplog) == []

    @pytest.mark.parametrize(
        ("kind", "which"),
        [(k, i) for k in sorted(_ACTIVATIONS) for i in range(len(_ACTIVATIONS[k][2]))],
    )
    def test_broken_template_warns(self, tmp_path, caplog, kind, which):
        spec, _, broken = _ACTIVATIONS[kind]
        _model_dir(
            tmp_path, specs={"decision": spec}, template=_template(broken[which])
        )
        with caplog.at_level(logging.WARNING):
            discovered, _ = _discover_embedded_adapters(str(tmp_path))
        assert len(discovered) == 1
        assert any("silently run on the base model" in w for w in _warnings(caplog))

    @pytest.mark.parametrize("kind", sorted(_ACTIVATIONS))
    def test_missing_template_warns(self, tmp_path, caplog, kind):
        _model_dir(tmp_path, specs={"decision": _ACTIVATIONS[kind][0]}, template=None)
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("no chat_template.jinja" in w for w in _warnings(caplog))

    def test_marker_only_in_the_generation_prompt_warns(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_template(_SR),
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("not inside" in w for w in _warnings(caplog))

    def test_wrong_marker_that_lands_last_is_caught(self, tmp_path, caplog):
        # With the wrong text the real template appends the token at the very end
        # of the conversation: one token, but outside the question turn.
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_template(_alora("### OTHER")),
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("not inside" in w for w in _warnings(caplog))

    def test_templates_using_break_and_generation_render(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _HEADER_SPEC},
            template=(
                "{% for i in range(3) %}{% if i == 1 %}{% break %}{% endif %}"
                "{% endfor %}{% generation %}{% endgeneration %}"
                + _template(_ACTIVATIONS["user_header"][1])
            ),
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert _warnings(caplog) == []

    def test_hostile_template_is_bounded(self, tmp_path, caplog, monkeypatch):
        from mellea.backends.adapters import adapter as adapter_module

        monkeypatch.setattr(adapter_module, "_TEMPLATE_PROBE_TIMEOUT_S", 1.0)
        _model_dir(
            tmp_path,
            specs={"decision": _HEADER_SPEC},
            template="{% for a in range(100000) %}{% for b in range(100000) %}"
            "{% endfor %}{% endfor %}",
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("longer than 1 seconds" in w for w in _warnings(caplog))

    def test_oversized_render_is_refused(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _HEADER_SPEC},
            template="{% for a in range(100000) %}{{ 'x' * 1000 }}{% endfor %}",
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("exceeds" in w for w in _warnings(caplog))


_FALLBACK_ENTRY = "{'decision': %s}"


class TestUnrenderableTemplateFallback:
    """When the template cannot be rendered, its adapter_map entry is judged."""

    @staticmethod
    def _template(entry: str | None) -> str:
        entry_map = "{}" if entry is None else _FALLBACK_ENTRY % entry
        return (
            "{%- set adapter_map = " + entry_map + " -%}"
            "{{ raise_exception('unsupported') }}"
        )

    def _warn(self, tmp_path, caplog, spec, entry) -> list[str]:
        _model_dir(tmp_path, specs={"decision": spec}, template=self._template(entry))
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        return _warnings(caplog)

    def test_good_entry_warns_only_that_it_could_not_render(self, tmp_path, caplog):
        warned = self._warn(
            tmp_path, caplog, _HEADER_SPEC, _alora(_USER_HEADER, site="role_header")
        )
        assert len(warned) == 1 and "Could not render" in warned[0]

    def test_missing_entry_is_reported(self, tmp_path, caplog):
        warned = self._warn(tmp_path, caplog, _HEADER_SPEC, None)
        assert any("has no 'decision' entry" in w for w in warned)

    def test_token_differing_from_the_index_is_reported(self, tmp_path, caplog):
        warned = self._warn(
            tmp_path, caplog, _HEADER_SPEC, _LORA.replace("decision", "x")
        )
        assert any("names control token" in w for w in warned)

    def test_marker_differing_from_the_spec_is_reported(self, tmp_path, caplog):
        warned = self._warn(
            tmp_path, caplog, _REFERENCE["specs"]["marker"], _alora("### OTHER")
        )
        assert any("spec's marker" in w for w in warned)

    def test_matching_marker_is_not_reported(self, tmp_path, caplog):
        warned = self._warn(
            tmp_path, caplog, _REFERENCE["specs"]["marker"], _alora("### SYNTH")
        )
        assert len(warned) == 1 and "Could not render" in warned[0]

    def test_unparsable_template_is_reported(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _HEADER_SPEC},
            template="{%- set adapter_map = { -%} {% if %}",
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("Could not parse" in w for w in _warnings(caplog))


def _index_with_token(token: str) -> dict:
    index = json.loads(json.dumps(_INDEX))
    index["adapters"][0]["control_token"]["token"] = token
    return index


class TestProbeIsContained:
    """The child interpreter is optional, isolated, and cannot take registration down."""

    @staticmethod
    def _good(tmp_path):
        return _model_dir(
            tmp_path,
            specs={"decision": _HEADER_SPEC},
            template=_template(_ACTIVATIONS["user_header"][1]),
        )

    @pytest.mark.parametrize("executable", ["", None, "/nonexistent/python"])
    def test_unusable_interpreter_falls_back_with_one_warning(
        self, tmp_path, caplog, monkeypatch, executable
    ):
        monkeypatch.setattr("sys.executable", executable)
        self._good(tmp_path)
        with caplog.at_level(logging.WARNING):
            discovered, _ = _discover_embedded_adapters(str(tmp_path))
        assert len(discovered) == 1
        warned = _warnings(caplog)
        assert len(warned) == 1 and "could not be started" in warned[0]

    def test_frozen_application_skips_the_child(self, tmp_path, caplog, monkeypatch):
        import subprocess

        monkeypatch.setattr("sys.frozen", True, raising=False)

        def forbidden(*args, **kwargs):
            raise AssertionError("the child must not be started")

        monkeypatch.setattr(subprocess, "run", forbidden)
        self._good(tmp_path)
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        warned = _warnings(caplog)
        assert len(warned) == 1 and "frozen application" in warned[0]

    def test_child_sees_no_inherited_environment(self, monkeypatch):
        from mellea.backends.adapters import adapter as adapter_module

        monkeypatch.setenv("MELLEA_PROBE_SENTINEL", "secret")
        monkeypatch.setattr(
            adapter_module,
            "_TEMPLATE_PROBE_SCRIPT",
            "import json, os, sys\n"
            "json.dump({'full': json.dumps(dict(os.environ)), 'inside': ''}, sys.stdout)",
        )
        seen, _ = adapter_module._render_chat_template("", [])
        assert "MELLEA_PROBE_SENTINEL" not in seen
        assert "secret" not in seen

    def test_windows_child_keeps_only_systemroot(self):
        from mellea.backends.adapters.adapter import _probe_environment

        environ = {"SYSTEMROOT": "C:\\Windows", "TOKEN": "x", "PATH": "p"}
        assert _probe_environment(windows=True, environ=environ) == {
            "SYSTEMROOT": "C:\\Windows"
        }
        assert _probe_environment(windows=False, environ=environ) == {}


class TestControlTokenComesFromTheIndex:
    def test_index_token_counted_when_the_template_agrees(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            index=_index_with_token("<|dec|>"),
            specs={"decision": _HEADER_SPEC},
            template=_template(
                _ACTIVATIONS["user_header"][1].replace("decision", "dec")
            ),
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert _warnings(caplog) == []

    def test_template_token_differing_from_the_index_warns(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            index=_index_with_token("<|dec|>"),
            specs={"decision": _HEADER_SPEC},
            template=_template(_ACTIVATIONS["user_header"][1]),
        )
        with caplog.at_level(logging.WARNING):
            _discover_embedded_adapters(str(tmp_path))
        assert any("silently run on the base model" in w for w in _warnings(caplog))


class TestMarkerSpec:
    def test_matching_template_no_warning(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_template(_ACTIVATIONS["marker"][1]),
        )
        with caplog.at_level(logging.WARNING):
            discovered, _ = _discover_embedded_adapters(str(tmp_path))
        assert discovered[0][1]["invocation_text"] == "### SYNTH"
        assert _warnings(caplog) == []

    def test_mismatching_template_still_warns(self, tmp_path, caplog):
        _model_dir(
            tmp_path,
            specs={"decision": _REFERENCE["specs"]["marker"]},
            template=_template(_alora("### OTHER")),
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
