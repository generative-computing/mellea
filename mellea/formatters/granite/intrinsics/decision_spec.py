# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a one-token decision adapter is asked a question: its `decision_specs` entry.

A Granite Switch checkpoint records, in `config.json` under `decision_specs`, the
prompt layout each decision adapter was trained on: its turns, how options are
written, which labels it reads, and the question types it answers. Granite
Switch's own serving route builds its prompts from that record, and so does
mellea, so a retrained adapter with a new layout is a checkpoint change, not a
mellea change.

This module mirrors the format and the rendering of `granite_switch.decision_spec`
(Granite Switch commit 54bc2cdbb859a121c0a38f400d3a464d3cb85833, documented in
its `docs/DECISION_ADAPTERS.md`) rather than importing it: that module is not in
a released `granite-switch`, and the package is only an optional dependency of
mellea (the `hf` extra) while decisions also run against a served model. Only the
resolved form the composer writes into `config.json` is read here, so composer
concerns (deriving `activation`, checking the marker against the adapter) are not
mirrored. Caller text is escaped by the caller before it reaches `render_question`.
"""

import string
from collections.abc import Sequence
from typing import Literal, Self

import pydantic

QuestionType = Literal["choice", "noul", "score"]
"""The question types a decision adapter can answer."""

NOUL_OPTIONS = ("yes", "no")
"""Option names of a `noul` question, in the order a caller presents them."""

_MESSAGE_FIELDS = frozenset({"state", "instructions", "options", "marker"})
_OPTION_LINE_FIELDS = ("label", "text")
_LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class DecisionSpecError(ValueError):
    """An invalid decision spec, or a question the spec cannot render."""


def _placeholders(template: str, where: str) -> list[str]:
    """Placeholder names of `template`; only plain `{name}` is allowed.

    Raises:
        DecisionSpecError: On a malformed template or a placeholder that is not a
            plain name (attribute, index, conversion or format spec).
    """
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as e:
        raise DecisionSpecError(f"{where}: {e}") from e
    names: list[str] = []
    for _, name, spec, conversion in parsed:
        if name is None:
            continue
        if not name.isidentifier() or spec or conversion:
            raise DecisionSpecError(f"{where}: placeholder {{{name}}} must be plain")
        names.append(name)
    return names


class SpecMessage(pydantic.BaseModel):
    """One turn of a decision question."""

    model_config = pydantic.ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class QuestionTypeSpec(pydantic.BaseModel):
    """Settings of one question type.

    Attributes:
        order: `noul` only: the order its `yes`/`no` options are rendered in.
            `None` keeps the caller's order.
        fallback_text: Text for an option with no description, by option name.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    order: list[str] | None = None
    fallback_text: dict[str, str] = pydantic.Field(default_factory=dict)


class DecisionSpec(pydantic.BaseModel):
    """A decision adapter's resolved prompt layout (a `decision_specs` entry).

    Attributes:
        activation: Where the adapter's control token lands: `marker` (before an
            invocation text in a user turn), `start` (sequence start), or
            `generation` (the generation prompt, as for an adapter invoked by
            the role header).
        invocation_marker: Text the prompt must carry exactly once for a
            `marker` adapter; empty otherwise.
        system_prompt: Optional system turn, used verbatim.
        messages: The turns of one question, in order; the last is a user turn.
        option_line: One option's line, with `{label}` and `{text}`.
        option_separator: Joins the option lines.
        empty_state: Rendered when there is no state.
        labels: `"letters"` (A to Z) or the explicit label pool, in trained order.
        request_instructions: Whether request-level instructions are `reject`ed
            or added to the system turn.
        question_types: The types the adapter answers.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    activation: Literal["marker", "start", "generation"]
    invocation_marker: str = ""
    system_prompt: str | None = None
    messages: list[SpecMessage] = pydantic.Field(min_length=1)
    option_line: str = "{label}: {text}"
    option_separator: str = "\n"
    empty_state: str = "(empty)"
    labels: Literal["letters"] | list[str] = "letters"
    request_instructions: Literal["reject", "system"] = "reject"
    question_types: dict[QuestionType, QuestionTypeSpec] = pydantic.Field(min_length=1)

    @pydantic.model_validator(mode="after")
    def _check_layout(self) -> Self:
        where = "decision spec"
        if sorted(_placeholders(self.option_line, f"{where} option_line")) != sorted(
            _OPTION_LINE_FIELDS
        ):
            raise DecisionSpecError(
                f"{where}: option_line must use {{label}} and {{text}} once each"
            )
        if len(self.invocation_marker) == 1:
            # Escaping splits a marker after its first character, which cannot
            # remove a one-character marker from caller text.
            raise DecisionSpecError(
                f"{where}: invocation_marker must be empty or at least two characters"
            )
        counts = dict.fromkeys(_MESSAGE_FIELDS, 0)
        for i, message in enumerate(self.messages):
            for name in _placeholders(message.content, f"{where} messages[{i}]"):
                if name not in _MESSAGE_FIELDS:
                    raise DecisionSpecError(
                        f"{where}: messages[{i}] uses unknown placeholder {{{name}}}"
                    )
                if name == "marker" and message.role != "user":
                    raise DecisionSpecError(
                        f"{where}: {{marker}} must be in a user turn"
                    )
                counts[name] += 1
        if self.messages[-1].role != "user":
            raise DecisionSpecError(f"{where}: the last message must be a user turn")
        if counts["options"] != 1:
            raise DecisionSpecError(
                f"{where}: messages must use {{options}} exactly once"
            )
        if counts["marker"] > 1:
            raise DecisionSpecError(f"{where}: {{marker}} may appear at most once")
        if counts["marker"] and not self.invocation_marker:
            raise DecisionSpecError(
                f"{where}: {{marker}} used with no invocation_marker"
            )
        if self.activation == "marker" and not (
            counts["marker"] == 1 and self.invocation_marker
        ):
            raise DecisionSpecError(
                f"{where}: a marker-activated adapter needs an invocation_marker "
                "and messages that place {marker} once"
            )
        if self.labels != "letters" and (
            len(self.labels) < 2
            or len(set(self.labels)) != len(self.labels)
            or not all(self.labels)
        ):
            raise DecisionSpecError(
                f"{where}: labels must be 'letters' or at least two distinct "
                "non-empty strings"
            )
        for qtype, settings in self.question_types.items():
            if settings.order is not None and (
                qtype != "noul" or sorted(settings.order) != sorted(NOUL_OPTIONS)
            ):
                raise DecisionSpecError(
                    f"{where}: only noul takes an order, a permutation of "
                    f"{list(NOUL_OPTIONS)}"
                )
        return self

    @property
    def label_pool(self) -> list[str]:
        """The labels the adapter was trained on, in order."""
        return list(_LETTERS) if self.labels == "letters" else list(self.labels)

    @property
    def header_triggered(self) -> bool:
        """Whether the prompt carries no marker text (the chat template activates it)."""
        return not self.invocation_marker


def option_order(
    spec: DecisionSpec, qtype: QuestionType, names: Sequence[str]
) -> list[int]:
    """The rendered order of a question's options.

    Args:
        spec: The adapter's spec.
        qtype: The question type.
        names: Option names, in the caller's order.

    Returns:
        `order` where `order[j]` is the caller index of the option rendered at
        position `j`, which the `j`-th label answers.

    Raises:
        DecisionSpecError: When the adapter does not answer `qtype`, or the
            names do not match the spec's `noul` order.
    """
    settings = spec.question_types.get(qtype)
    if settings is None:
        raise DecisionSpecError(
            f"this decision adapter does not answer {qtype!r} questions; it answers "
            f"{sorted(spec.question_types)}"
        )
    if settings.order is None:
        return list(range(len(names)))
    if sorted(names) != sorted(settings.order):
        raise DecisionSpecError(
            f"{qtype} options {list(names)} do not match the spec's order "
            f"{settings.order}"
        )
    return [list(names).index(n) for n in settings.order]


def render_question(
    spec: DecisionSpec,
    *,
    qtype: QuestionType,
    state: str | None,
    instructions: str,
    options: Sequence[tuple[str, str | None]],
) -> list[tuple[str, str]]:
    """Render one question as `(role, content)` turns.

    Args:
        spec: The adapter's spec.
        qtype: The question type.
        state: The state text, escaped by the caller. Empty renders the spec's
            `empty_state`. `None` means the conversation itself is the state:
            turns that only carry `{state}` are left out.
        instructions: The question text, escaped by the caller.
        options: `(name, description)` per option in the caller's order, text
            escaped by the caller. A missing description falls back to the
            spec's `fallback_text` for the name, then to the name.

    Returns:
        The turns, preceded by a system turn when the spec has a system prompt.

    Raises:
        DecisionSpecError: When the adapter does not answer `qtype` or has fewer
            labels than options.
    """
    pool = spec.label_pool
    if len(options) > len(pool):
        raise DecisionSpecError(
            f"{len(options)} options, but this decision adapter has only "
            f"{len(pool)} labels"
        )
    order = option_order(spec, qtype, [name for name, _ in options])
    fallback = spec.question_types[qtype].fallback_text
    lines = []
    for label, i in zip(pool, order, strict=False):
        name, description = options[i]
        text = description if description else fallback.get(name, name)
        lines.append(spec.option_line.format(label=label, text=text))
    values = {
        "state": state if state else spec.empty_state,
        "instructions": instructions,
        "options": spec.option_separator.join(lines),
        "marker": spec.invocation_marker,
    }
    turns: list[tuple[str, str]] = [
        (m.role, m.content.format(**values))
        for m in spec.messages
        if state is not None or set(_placeholders(m.content, "message")) != {"state"}
    ]
    if spec.system_prompt:
        turns.insert(0, ("system", spec.system_prompt))
    return turns
