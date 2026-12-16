# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generate-cli-reference.py."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# docs/docs relative to this script (tooling/docs-autogen/)
DOCS_ROOT = Path(__file__).parent.parents[1] / "docs" / "docs"


@pytest.fixture(scope="module")
def click_app():
    """Import and return the Click command tree for the `m` CLI."""
    import typer.main

    from cli.m import cli

    return typer.main.get_command(cli)


@pytest.fixture(scope="module")
def generated_md(click_app):
    """Generate the full CLI reference Markdown string."""
    from generate_cli_reference import generate_cli_reference

    return generate_cli_reference(click_app, docs_root=DOCS_ROOT)


# ---------------------------------------------------------------------------
# Import / introspection tests
# ---------------------------------------------------------------------------


def test_click_app_is_group(click_app):
    """Root app should be a Click Group with commands."""
    assert hasattr(click_app, "commands")
    assert len(click_app.commands) > 0


EXPECTED_TOP_LEVEL = {"serve", "adapter", "alora", "decompose", "eval", "fix"}


def test_all_top_level_commands_present(click_app):
    """All expected top-level commands must be discovered."""
    assert EXPECTED_TOP_LEVEL <= set(click_app.commands.keys())


EXPECTED_SUBCOMMANDS = {
    "adapter": {"train", "upload", "add-readme"},
    "alora": {"train", "upload", "add-readme"},
    "decompose": {"run"},
    "eval": {"run"},
    "fix": {"genslots"},
}


@pytest.mark.parametrize(
    "group,expected_subs", list(EXPECTED_SUBCOMMANDS.items()), ids=EXPECTED_SUBCOMMANDS
)
def test_subcommands_present(click_app, group, expected_subs):
    """Each command group must contain its expected subcommands."""
    cmd = click_app.commands[group]
    assert hasattr(cmd, "commands"), f"{group} should be a command group"
    assert expected_subs <= set(cmd.commands.keys())


def test_serve_is_not_a_group(click_app):
    """serve is a direct command, not a group."""
    serve = click_app.commands["serve"]
    assert not hasattr(serve, "commands")


def test_alora_alias_is_hidden(click_app):
    """The deprecated `m alora` alias must stay in the tree but be hidden."""
    alora = click_app.commands["alora"]
    assert getattr(alora, "hidden", False), "m alora must be hidden from help"


def test_generated_reference_excludes_hidden_alias(generated_md):
    """Hidden deprecated aliases are not documented."""
    assert "## `m adapter`" in generated_md
    assert "## `m alora`" not in generated_md


# ---------------------------------------------------------------------------
# Docstring parsing tests
# ---------------------------------------------------------------------------


def test_parse_docstring_sections_basic():
    from generate_cli_reference import _parse_docstring_sections

    result = _parse_docstring_sections(
        """One-line summary.

    Extended body here.

    Prerequisites:
        Some prereq.

    See Also:
        guide: foo/bar
    """
    )
    assert result["summary"] == "One-line summary."
    assert "Extended body" in result["body"]
    assert "Some prereq" in result["Prerequisites"]
    assert "guide: foo/bar" in result["See Also"]


def test_parse_docstring_sections_empty():
    from generate_cli_reference import _parse_docstring_sections

    result = _parse_docstring_sections(None)
    assert result["summary"] == ""
    assert result["body"] == ""


def test_parse_see_also():
    from generate_cli_reference import _parse_see_also

    links = _parse_see_also("guide: how-to/my-page\nguide: advanced/other")
    assert links == [("guide", "how-to/my-page"), ("guide", "advanced/other")]


def test_guide_extension_matches_disk(tmp_path):
    """A `See Also` target that is `.mdx` on disk must link as `.mdx`, not `.md`."""
    from generate_cli_reference import _guide_extension

    (tmp_path / "community").mkdir()
    (tmp_path / "community" / "plugins.mdx").write_text("jsx page")
    (tmp_path / "how-to").mkdir()
    (tmp_path / "how-to" / "plain.md").write_text("md page")

    assert _guide_extension("community/plugins", tmp_path) == ".mdx"
    assert _guide_extension("how-to/plain", tmp_path) == ".md"
    # Unknown target and unknown docs root both fall back to `.md`.
    assert _guide_extension("how-to/missing", tmp_path) == ".md"
    assert _guide_extension("community/plugins", None) == ".md"


# ---------------------------------------------------------------------------
# Generated output tests
# ---------------------------------------------------------------------------


def test_frontmatter_present(generated_md):
    assert generated_md.startswith("---\n")
    assert 'title: "CLI Reference"' in generated_md


def test_all_commands_in_output(generated_md):
    """Every expected command should appear as a heading in the output."""
    assert "## `m serve`" in generated_md
    assert "## `m adapter`" in generated_md
    assert "## `m decompose`" in generated_md
    assert "## `m eval`" in generated_md
    assert "## `m fix`" in generated_md


def test_subcommands_in_output(generated_md):
    """Subcommands should appear as H3 headings."""
    assert "### `m adapter train`" in generated_md
    assert "### `m adapter upload`" in generated_md
    assert "### `m decompose run`" in generated_md
    assert "### `m eval run`" in generated_md
    assert "### `m fix genslots`" in generated_md


def test_options_tables_present(generated_md):
    """Options tables should be present for commands with flags."""
    assert "| Flag | Type | Default | Description |" in generated_md


def test_prerequisites_rendered(generated_md):
    """Prerequisites should be rendered as blockquote callouts."""
    assert "> **Prerequisites:**" in generated_md


def test_see_also_links_rendered(generated_md):
    """See also links should be rendered as markdown links."""
    assert "**See also:**" in generated_md
    # Should contain at least one relative link
    assert re.search(r"\[.*?\]\(\.\./.*?\)", generated_md)


def test_see_also_targets_exist(click_app):
    """Every See Also path in CLI docstrings must resolve to a real docs page.

    This guards against stale Mintlify paths surviving migration to Docusaurus.
    Paths are checked relative to docs/docs/ in the repo root.
    """
    from generate_cli_reference import _parse_docstring_sections, _parse_see_also

    docs_root = DOCS_ROOT

    missing: list[str] = []

    def _check_command(full_name: str, cmd) -> None:  # type: ignore[no-untyped-def]
        sections = _parse_docstring_sections(cmd.help)
        see_also = sections.get("See Also", "")
        if not see_also:
            return
        for kind, path in _parse_see_also(see_also):
            if kind != "guide":
                continue
            # The generator produces ../<path><ext> relative to reference/cli.md,
            # which means docs/<path>.md or docs/<path>.mdx must exist.
            candidate_md = docs_root / f"{path}.md"
            candidate_mdx = docs_root / f"{path}.mdx"
            if not candidate_md.exists() and not candidate_mdx.exists():
                missing.append(f"{full_name}: See Also path '{path}' not found")

    for cmd_name, cmd in click_app.commands.items():
        if hasattr(cmd, "commands") and cmd.commands:
            for sub_name, sub_cmd in cmd.commands.items():
                _check_command(f"m {cmd_name} {sub_name}", sub_cmd)
        else:
            _check_command(f"m {cmd_name}", cmd)

    assert not missing, "Broken See Also paths:\n" + "\n".join(missing)


def test_see_also_link_extensions_resolve(generated_md):
    """Every generated `See Also` link must point at a file that exists on disk.

    Guards the extension choice specifically: a link emitted as `.md` for a page
    that is actually `.mdx` (or vice versa) breaks the Docusaurus build, and
    checking "either extension exists" would not catch it.
    """
    urls: list[str] = []
    for target in re.findall(r"\*\*See also:\*\* (.+)", generated_md):
        urls.extend(re.findall(r"\]\((\.\./[^)]+)\)", target))

    assert urls, "No See Also guide links found to verify"

    # Links are relative to docs/reference/cli.md, so `../x.md` → docs/x.md.
    broken = [
        url for url in urls if not (DOCS_ROOT / url.removeprefix("../")).is_file()
    ]
    assert not broken, "See Also links do not resolve on disk:\n" + "\n".join(broken)


def test_synopsis_present(generated_md):
    """Each command should have a code-fenced synopsis."""
    assert "```bash\nm serve" in generated_md
    assert "```bash\nm adapter train" in generated_md


def test_output_sections_rendered(generated_md):
    """Output sections should be rendered for commands that define them."""
    assert "**Output:**" in generated_md


def test_no_double_backticks_in_output(generated_md):
    """No RST-style double-backticks should appear in the generated output."""
    # After frontmatter, strip code blocks, then check for ``
    content = generated_md.split("---", 2)[-1]
    non_code = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
    assert "``" not in non_code, "Double backticks found outside code blocks"


def test_strict_validation_passes(click_app):
    """Strict validation should pass with no errors for all current commands."""
    from generate_cli_reference import validate_cli_reference

    errors = validate_cli_reference(click_app)
    assert errors == [], f"Strict validation errors: {errors}"


def test_no_mdx_or_framework_specific_syntax(generated_md):
    """Output should be standard Markdown, no MDX components."""
    assert "<Callout" not in generated_md
    assert "<Tab" not in generated_md
    assert "import " not in generated_md.split("---")[-1]  # After frontmatter


def test_verbatim_blocks_rendered(generated_md):
    """Click \\b verbatim blocks must appear in the generated docs.

    `m fix genslots` contains \\b-delimited sections (Rewrites, Best
    practices) that are visible in `--help` output.  These were previously
    silently dropped because they appear after `Raises:` in the docstring,
    which the generator never renders.  They should now appear correctly
    formatted.
    """
    assert "**Best practices:**" in generated_md, "Best practices block missing"
    assert "**Rewrites:**" in generated_md, "fix genslots Rewrites block missing"
    assert "GenerativeStub" in generated_md, "fix genslots rewrite target missing"


def test_bullet_blocks_not_in_code_fence(generated_md):
    """Bullet-list \\b blocks must render as markdown lists, not code fences.

    Rewrites / Best practices start with `- ` items and should be plain
    markdown bullets so they render properly in the browser, not as
    monospace preformatted blocks.
    """
    # Find the Best practices section and verify the bullet follows as plain text
    idx = generated_md.index("**Best practices:**")
    # Next non-empty line after the heading should be a markdown bullet, not ```
    after = generated_md[idx:].split("\n")
    content_lines = [ln for ln in after[1:] if ln.strip()]
    assert content_lines[0].startswith("- "), (
        f"Expected markdown bullet after Best practices, got: {content_lines[0]!r}"
    )
    assert content_lines[0] != "```", "Best practices content is inside a code fence"


def test_extract_verbatim_blocks_basic():
    """_extract_verbatim_blocks should split on \\x08 and return each block."""
    from generate_cli_reference import _extract_verbatim_blocks

    text = "Summary.\n\nRaises:\n    SomeError: ...\n\x08\nModes:\n  foo  bar\n\x08\nBest practices:\n  - do X\n"
    blocks = _extract_verbatim_blocks(text)
    assert len(blocks) == 2
    assert blocks[0].startswith("Modes:")
    assert "foo  bar" in blocks[0]
    assert blocks[1].startswith("Best practices:")
    assert "do X" in blocks[1]


def test_extract_verbatim_blocks_empty():
    """No \\b chars means no verbatim blocks."""
    from generate_cli_reference import _extract_verbatim_blocks

    assert _extract_verbatim_blocks("plain text with no backspace") == []
    assert _extract_verbatim_blocks("") == []
