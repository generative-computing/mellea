# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `m adapter` command group name and its `m alora` alias.

The group was renamed from `alora` to `adapter`; the old spelling is kept as a
hidden deprecated alias that must keep working (and keep warning) until it is
removed in a later major release.
"""

import pytest
from typer.testing import CliRunner

pytest.importorskip("huggingface_hub", reason="huggingface_hub not installed")

from cli.m import cli

runner = CliRunner()


def test_root_help_lists_adapter_and_hides_alora():
    """`m --help` advertises `adapter`; the deprecated `alora` alias stays hidden."""
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0, result.output
    assert "adapter" in result.output
    assert "alora" not in result.output


def test_alora_alias_invokes_the_command_and_warns(monkeypatch, tmp_path):
    """`m alora upload ...` still runs, but says the spelling is deprecated."""
    monkeypatch.setattr("cli.adapter.upload.upload_model", lambda **kwargs: None)

    result = runner.invoke(
        cli, ["alora", "upload", str(tmp_path), "--name", "acme/stembolts"]
    )

    assert result.exit_code == 0, result.output
    assert "deprecated" in result.output
    assert "m adapter" in result.output


def test_canonical_spelling_does_not_warn(monkeypatch, tmp_path):
    """`m adapter upload ...` runs without the deprecation warning."""
    monkeypatch.setattr("cli.adapter.upload.upload_model", lambda **kwargs: None)

    result = runner.invoke(
        cli, ["adapter", "upload", str(tmp_path), "--name", "acme/stembolts"]
    )

    assert result.exit_code == 0, result.output
    assert "deprecated" not in result.output


def test_train_type_option_selects_the_adapter_type(monkeypatch, tmp_path):
    """`--type` (renamed from `--adapter`) reaches `train_model` as `adapter_type`."""
    captured: dict = {}
    monkeypatch.setattr(
        "cli.adapter.train.train_model", lambda **kwargs: captured.update(kwargs)
    )

    result = runner.invoke(
        cli,
        [
            "adapter",
            "train",
            "data.jsonl",
            "--basemodel",
            "ibm-granite/granite-3.3-2b-instruct",
            "--outfile",
            str(tmp_path / "adapter"),
            "--type",
            "lora",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["adapter_type"] == "lora"
