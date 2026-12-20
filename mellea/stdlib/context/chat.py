# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat-style context with pluggable compaction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Self, cast

from mellea.backends.context_lengths import get_context_length
from mellea.backends.model_ids import ModelIdentifier
from mellea.core import (
    CBlock,
    Component,
    Context,
    ModelOutputThunk,
    Span,
    TemplateRepresentation,
)
from mellea.core.utils import MelleaLogger

if TYPE_CHECKING:
    from collections.abc import Callable

    from mellea.formatters import TemplateFormatter
    from mellea.stdlib.context.compactor import InlineCompactor

logger = MelleaLogger.get_logger()

# A measured reply is used to correct the `len // 4` estimates only when the
# items it covers are estimated at this many tokens or more. Below that, fixed
# overhead in the measurement (system prompt, chat template) dominates and the
# ratio is unreliable, as on a first turn with a short question and reply.
_MIN_MEASURED_ESTIMATE = 100

# The correction is clamped to this range, so one unusual measurement cannot
# shrink or inflate every item's cost by more than a factor of two.
_MIN_USAGE_SCALE = 0.5
_MAX_USAGE_SCALE = 2.0


class ChatContext(Context):
    """Chat context that accumulates turns and optionally compacts on each `add`.

    By default the context performs **no compaction** — the full history is
    retained. Compaction is opt-in: pass `compactor=` for a custom
    strategy, or `window_size=` as sugar for `WindowCompactor(size=...)`.

    Independently of compaction, a token budget can cap what
    `view_for_generation` forwards to the model: pass
    `token_context_length_limit=` for an explicit cap, or `model_id=` to
    derive the cap from the model's known context length. These operate at
    view time (newest-first, dropping oldest) and compose on top of any
    compaction already applied at `add` time.

    Note:
        Compaction is applied at `add()` time and persists in the linked
        list, so `as_list()` and `view_for_generation()` both reflect the
        post-compaction history. Callers that use `len(ctx.as_list())` as a
        session-wide interaction count will silently undercount once the
        compactor fires — track turn counts out-of-band (e.g. on the
        session) if you need them.

    Args:
        compactor (InlineCompactor | None): The compactor invoked on every
            `add`. `None` (the default) means no compaction; full history
            is kept.
        window_size (int | None): Sugar that constructs a
            `WindowCompactor(size=window_size)`, whose default
            `pin_predicate` is `pin_system`. Mutually exclusive with
            `compactor`. `None` (the default) means no windowing.

            **Behavior change (deliberate):** before the compaction refactor,
            `window_size=N` was a raw last-N view (`as_list(N)`) with no
            pinning — a system message could age out and exactly `N` items
            were returned. It now pins the system message (which therefore
            survives) and the `size` limit counts only the non-pinned body,
            so the returned view can exceed `N` items. To recover the old
            drop-in semantics, pass
            `compactor=WindowCompactor(size=N, pin_predicate=pin_nothing)`.
        token_context_length_limit (int | None): Explicit token budget cap
            for `view_for_generation`. Overrides the model-derived limit when
            set. `None` (the default) means no token cap.
        model_id (str | ModelIdentifier | None): Optional model identifier
            used for automatic context-window sizing. When set and
            `token_context_length_limit` is not provided,
            `view_for_generation` looks up the model's known context length
            and uses it as the token budget.

    Class Attributes:
        _propagated_fields: Instance-attribute names copied into every descendant
            node built via `__new__` (by `Context.from_previous`, `_make_root()`,
            and `_rebuild_chat_context()`). Extends the base `Context` tuple; add
            new `ChatContext` fields here so they propagate automatically.
    """

    _propagated_fields: tuple[str, ...] = (
        *Context._propagated_fields,
        "_compactor",
        "_token_context_length_limit",
        "_model_id",
    )

    def __init__(
        self,
        *,
        compactor: InlineCompactor | None = None,
        window_size: int | None = None,
        token_context_length_limit: int | None = None,
        model_id: str | ModelIdentifier | None = None,
    ) -> None:
        """Initialize a ChatContext with an optional compactor, token budget, and model binding."""
        if compactor is not None and window_size is not None:
            raise ValueError(
                "ChatContext: pass either `compactor` or `window_size`, not both."
            )
        if compactor is not None:
            from mellea.stdlib.context.compactor import InlineCompactor

            if not isinstance(compactor, InlineCompactor):
                raise TypeError(
                    f"ChatContext requires an InlineCompactor; got "
                    f"{type(compactor).__name__}. Wrap it in ThresholdCompactor, "
                    "use via react(compactor=...), or call compact(ctx, ...) "
                    "manually instead."
                )
        super().__init__()
        if compactor is None and window_size is not None:
            from mellea.stdlib.context.compactor import WindowCompactor

            self._compactor: InlineCompactor | None = WindowCompactor(size=window_size)
        else:
            self._compactor = compactor
        self._token_context_length_limit = token_context_length_limit
        self._model_id: str | ModelIdentifier | None = model_id

    @property
    def model_id(self) -> str | ModelIdentifier | None:
        """The model identifier bound to this context, or `None` if unbound."""
        return self._model_id

    def _make_root(self, model_id: str | ModelIdentifier | None) -> ChatContext:
        """Return a new empty root `ChatContext`, propagating all `_propagated_fields` then binding `model_id`.

        Builds via `type(self).__new__(...)` (not `type(self)()`), so a subclass
        gets an instance of itself back rather than being demoted to
        `ChatContext`, and a subclass with required constructor arguments does not
        raise `TypeError` here (the subclass `__init__` is deliberately not
        re-run). Subclass configuration travels via `_propagated_fields`.
        """
        cls = type(self)
        new = cls.__new__(cls)
        Context.__init__(new)
        for field in self._propagated_fields:
            setattr(new, field, getattr(self, field))
        # Override whatever _propagated_fields copied for _model_id: the caller
        # explicitly supplies the model_id to bind (e.g. _bind_model changes it).
        new._model_id = model_id
        return new

    def _bind_model(self, model_id: str | ModelIdentifier) -> ChatContext:
        """Return a new root `ChatContext` with the given model bound, preserving compactor and token budget.

        Internal use only — called by `MelleaSession` to wire the backend's
        model identifier into the context at session construction and after
        `reset()`. To bind a model at construction time, pass `model_id=`
        directly to `ChatContext()`.

        Args:
            model_id: The model identifier to associate with this context.

        Returns:
            ChatContext: A new root `ChatContext` with `_model_id` set.

        Raises:
            ValueError: If called on a non-root (non-empty) context. History
                would be silently discarded, so this is disallowed. Create a
                new `ChatContext(model_id=...)` instead.
        """
        if not self.is_root_node:
            raise ValueError(
                "_bind_model() must be called on a root (empty) ChatContext. "
                "To bind a model on a context that already has history, create a "
                "new ChatContext(model_id=...) before adding items."
            )
        return self._make_root(model_id)

    def new_instance(self) -> Self:
        """Return a new empty root `ChatContext`, preserving compactor, token budget, and `model_id`.

        Use this instead of `reset_to_new()` when you need to preserve the
        configuration of an existing instance. `reset_to_new()` is a classmethod
        that returns a bare `ChatContext()` with no configuration.

        Narrows the base `Context.new_instance()` return (`Context`) to `Self`, so
        a subclass gets an instance of its own type back. `_make_root` builds via
        `type(self).__new__(...)`, so the runtime guarantee matches this static
        type.

        Returns:
            Self: A fresh root context of the same concrete subtype with the same
            compactor, `token_context_length_limit`, and `model_id` as this
            instance, but no history.
        """
        return cast("Self", self._make_root(self._model_id))

    def add(self, c: Span) -> Self:
        """Append `c` and run the compactor; return the resulting context.

        Args:
            c (Span): The component, content
                block, or model output to append.

        Returns:
            Self: A new context of the same concrete subtype carrying the same
            configuration. Returning `Self` (not the hard-coded `ChatContext`)
            keeps a subclass statically its own type, matching the runtime
            `type(self)` construction below.
        """
        # `type(self)`, not `ChatContext`, so a subclass gets an instance of
        # itself back rather than being silently demoted to `ChatContext`.
        # Typed as `ChatContext` (not `Self`) because `compact()` below returns
        # `ChatContext`; the final `cast` re-narrows to `Self` for the return.
        # `from_previous` already copies `_propagated_fields` from `self` onto the
        # new node, so no explicit copy is needed here.
        new: ChatContext = type(self).from_previous(self, c)
        if self._compactor is not None:
            new = self._compactor.compact(new)
            # The built-in compactors rebuild via `type(ctx)`, so they preserve
            # the concrete subtype. A *custom* `InlineCompactor` need not — its
            # `compact()` may return a plain `ChatContext`, which would make the
            # `Self` cast below unsound (issue #1522). If the returned type was
            # demoted, rebuild the compacted history back into `type(self)`,
            # re-copying `_propagated_fields` so subclass-owned state survives.
            if type(new) is not type(self):
                new = _rebuild_chat_context(new.as_list(), source=self)
        # `new` is now guaranteed to be a `type(self)` instance (either the
        # compactor preserved it, or the rebuild above restored it), so the cast
        # informs the checker of what the runtime guarantees.
        return cast("Self", new)

    def view_for_generation(self) -> list[Span] | None:
        """Return the components to forward to the model.

        Compaction is applied at `add` time (Pattern 1), so the stored history
        is already post-compaction. A token budget, if configured, is applied
        here on top of that:

        1. Explicit `token_context_length_limit` — token cap, overrides model table.
        2. Model-derived context length looked up via `model_id`.
        3. No token limit — return the full (post-compaction) history.

        `None` is returned when the underlying history is non-linear.

        Returns:
            list[Span] | None: Ordered list of
            context entries, or `None` if the history is non-linear.
        """
        if self._token_context_length_limit is not None:
            return self._as_list_token_budget(self._token_context_length_limit)

        if self._model_id is not None:
            token_budget = get_context_length(self._model_id)
            if token_budget is not None:
                return self._as_list_token_budget(token_budget)

        return self.as_list()

    def _usage_scale(self, items: list[Span], estimate: Callable[[int], int]) -> float:
        """Return how far off the `len // 4` estimates were for this context.

        Compares the token usage measured on the newest verifiable reply in
        `items` with the estimated cost of the items that reply was generated
        from: the items recorded as sent, the action, and the reply itself.
        Every estimate is multiplied by the result, so `2.0` means the
        estimates were half the real count.

        The scan walks `items` newest-first and skips a reply whose
        measurement cannot be verified — no recorded usage, a different model
        than the context's, no receipt of what was sent (`_call.context`),
        sent-items that do not match this history, or a measured segment too
        small to give a reliable ratio — then keeps looking at older replies,
        so one foreign or receipt-less reply does not disable the correction
        for the rest of the conversation.

        The measured count also includes overhead that is not part of any
        item (system prompt, chat template, tool schemas), so the result folds
        a share of that overhead into every item's cost. This overlaps with the
        0.75 headroom in `_as_list_token_budget`, which reserves room for the
        same overhead. Requiring at least `_MIN_MEASURED_ESTIMATE` estimated
        tokens and clamping the result to `_MIN_USAGE_SCALE` to
        `_MAX_USAGE_SCALE` keeps the effect small.

        Returns `1.0`, meaning no correction, when no reply in `items` yields
        a verifiable measurement. The estimates are then used as they are:
        `_estimate_tokens` over the formatter render, counting tool-call
        arguments and reasoning text unconditionally.

        Args:
            items (list[Span]): The context's items, oldest first.
            estimate (Callable[[int], int]): Returns the `len // 4` estimate
                for the item at a given position in `items`.

        Returns:
            float: Measured tokens divided by estimated tokens, clamped to
            `_MIN_USAGE_SCALE` to `_MAX_USAGE_SCALE`, or `1.0` if that cannot
            be worked out for any reply.
        """
        from mellea.stdlib.context.compactor import _usage_total

        for idx in reversed(range(len(items))):
            item = items[idx]
            if not isinstance(item, ModelOutputThunk):
                continue
            if item.generation.usage is None:
                continue

            if not _model_matches(self._model_id, item.generation.model):
                continue

            receipt = item._call.context
            if receipt is None:
                continue

            action_idx = idx - 1
            start = action_idx - len(receipt)
            if start < 0:
                continue
            if items[action_idx] is not item._call.action:
                continue
            if any(a is not b for a, b in zip(items[start:action_idx], receipt)):
                continue

            measured = _usage_total(item.generation.usage)
            if measured is None:
                continue
            estimated = sum(estimate(i) for i in range(start, idx + 1))
            if estimated < _MIN_MEASURED_ESTIMATE:
                continue
            return min(max(measured / estimated, _MIN_USAGE_SCALE), _MAX_USAGE_SCALE)

        return 1.0

    def _as_list_token_budget(self, token_budget: int) -> list[Span]:
        """Return history items that fit within *token_budget*, dropping oldest first.

        Walks the history from newest to oldest, accumulating items until
        adding the next item would exceed the budget. The returned list is in
        chronological order (oldest-first), matching `as_list` behaviour. Tool
        results at its start whose tool call did not fit are dropped too,
        since chat APIs reject a tool result without its call.

        Each item's token count starts as an estimate of about 4 characters
        per token (see `_estimate_tokens`), using the string produced by
        `TemplateFormatter` for the bound model, the same renderer used at
        generation time. When the newest verifiable reply carries measured
        token usage from the bound model, every estimate is multiplied by the
        ratio of measured to estimated tokens for the items that reply was
        generated from (see `_usage_scale`), which corrects for the model's
        tokenizer and chat template. Otherwise the estimates are used as they
        are: `_estimate_tokens` over the formatter render, counting tool-call
        arguments and reasoning text unconditionally.

        A 0.75 headroom factor (retaining 75% of the rated context length)
        reserves capacity for the system prompt, injected tool schemas, the
        current action, and the model's response. When the measured
        correction applies, it already includes a share of that overhead, so
        the two overlap (see `_usage_scale`). Use `window_size` / a compactor
        for precise item-count control.

        Args:
            token_budget (int): The model's context length in tokens.

        Returns:
            list[Span]: The newest items that fit, oldest first.
        """
        from mellea.formatters import TemplateFormatter  # deferred: circular import

        formatter = (
            TemplateFormatter(self._model_id) if self._model_id is not None else None
        )
        effective_budget = int(token_budget * 0.75)
        items = self.as_list()
        # Items are rendered only when their estimate is needed, so a long
        # history is not rendered beyond what the budget can hold.
        estimates: dict[int, int] = {}

        def estimate(i: int) -> int:
            if i not in estimates:
                estimates[i] = _estimate_tokens(items[i], formatter)
            return estimates[i]

        scale = self._usage_scale(items, estimate)
        collected: list[Span] = []
        spent = 0
        for i in reversed(range(len(items))):
            cost = max(1, round(estimate(i) * scale))
            if spent + cost > effective_budget:
                break
            collected.append(items[i])
            spent += cost
        dropped = len(items) - len(collected)
        if dropped:
            logger.debug(
                "Context truncated: dropped %d item(s) to stay within %d-token budget "
                "(effective budget after 0.75 headroom: %d tokens, used: %d tokens, "
                "estimate scale from measured usage: %.2f).",
                dropped,
                token_budget,
                effective_budget,
                spent,
                scale,
            )
        collected.reverse()
        # Dropping the oldest items can leave tool results whose tool call was
        # dropped; providers reject those, so drop them too.
        orphaned = _leading_orphan_tool_results(collected) if dropped else 0
        if orphaned == len(collected) and orphaned:
            # Nothing newer is left, so the model gets none of the tool output
            # it just asked for. Dropping is still needed under a hard budget,
            # but it should not go unnoticed.
            logger.warning(
                "Context truncated: dropped the %d newest item(s), all tool "
                "result(s), because their tool call did not fit in the %d-token "
                "budget; the model will not see this tool output. Raise the "
                "context length limit or shorten the tool-call arguments.",
                orphaned,
                token_budget,
            )
            collected = []
        elif orphaned:
            logger.debug(
                "Context truncated: also dropped %d tool result(s) whose tool call "
                "did not fit in the budget.",
                orphaned,
            )
            collected = collected[orphaned:]
        return collected


def _rebuild_chat_context(
    components: list[Span],
    *,
    source: ChatContext,
    compactor: InlineCompactor | None = None,
    token_context_length_limit: int | None = None,
    model_id: str | ModelIdentifier | None = None,
    cls: type[ChatContext] | None = None,
) -> ChatContext:
    """Build a fresh `ChatContext` linked-list without triggering compaction.

    Manual node construction sidesteps `ChatContext.add` so compactors don't
    recurse into their own compactor while rebuilding history. Every node is
    given the same configuration so the rebuilt context behaves identically to
    its source (e.g. token-budget views still apply).

    Subclass state is preserved: every attribute named in the concrete class's
    `_propagated_fields` is copied from `source` onto each rebuilt node — not
    just the three built-in `ChatContext` fields — so a subclass that registers
    its own field there keeps it across compaction rather than losing it (and
    then raising `AttributeError` on the next `add`). The three built-in fields
    can be overridden via the explicit `compactor` / `token_context_length_limit`
    / `model_id` arguments; any that is left `None` falls back to `source`'s
    value.

    Note:
        Nodes are constructed via `cls.__new__(cls)` and configured by copying
        fields, so the subclass initializer is deliberately not re-run. A
        subclass whose invariants live only in `__init__` (rather than in
        `_propagated_fields`) will not have them re-established here; register
        such state in `_propagated_fields` so it propagates.

    Migration:
        `source` is now a **required** keyword argument (it was absent before the
        subclass-preservation change). Custom compactors that call this helper —
        including the documented `custom_compactor` recipe — must pass
        `source=ctx` so the rebuilt nodes inherit `type(ctx)` and its
        `_propagated_fields`. It is required rather than optional because a
        missing `source` would silently discard subclass identity and state (the
        exact regression this argument fixes). The `compactor` /
        `token_context_length_limit` / `model_id` arguments still default to
        `None`; a `None` now inherits the corresponding value from `source`
        rather than clearing the field.

    Args:
        components: Components to materialise as the new context, in order.
        source: The context being rebuilt. Its `_propagated_fields` values are
            copied onto every node so subclass-owned state survives.
        compactor: Compactor to attach to every node; when `None`, `source`'s
            compactor is used.
        token_context_length_limit: Token budget to attach to every node; when
            `None`, `source`'s value is used.
        model_id: Model identifier to attach to every node; when `None`,
            `source`'s value is used.
        cls: The concrete `ChatContext` subtype to construct. Defaults to
            `type(source)` so a subclassed context is rebuilt as its own type
            rather than being demoted to `ChatContext`.

    Returns:
        A new context of type `cls` whose linear history is exactly `components`.
    """
    target_cls = cls if cls is not None else type(source)
    overrides = {
        "_compactor": compactor,
        "_token_context_length_limit": token_context_length_limit,
        "_model_id": model_id,
    }

    def _configure(node: ChatContext) -> None:
        # Copy every propagated field from the source so subclass-owned state
        # survives compaction; explicit non-None overrides take precedence.
        for field in source._propagated_fields:
            setattr(node, field, getattr(source, field))
        for field, value in overrides.items():
            if value is not None:
                setattr(node, field, value)

    ctx: ChatContext = target_cls.__new__(target_cls)
    Context.__init__(ctx)
    _configure(ctx)
    for c in components:
        new: ChatContext = target_cls.__new__(target_cls)
        new._previous = ctx
        new._data = c
        new._is_root = False
        new._is_chat_context = ctx._is_chat_context
        _configure(new)
        ctx = new
    return ctx


def _is_tool_result(item: Span) -> bool:
    """Return whether `item` is sent to the model as a `tool` message.

    That is a `Message` with role `tool` (such as a `ToolMessage`), or any other
    component whose `TemplateRepresentation` declares `role="tool"`, which
    `ChatFormatter.to_chat_messages` serialises as a tool message too.

    Args:
        item (Span): One history item.

    Returns:
        bool: `True` if the item becomes a tool message.
    """
    from mellea.stdlib.components.chat import Message  # deferred: circular import

    if isinstance(item, Message):
        return item.role == "tool"
    if isinstance(item, CBlock | ModelOutputThunk) or not isinstance(item, Component):
        return False
    tr = item.format_for_llm()
    return isinstance(tr, TemplateRepresentation) and tr.role == "tool"


def _leading_orphan_tool_results(kept: list[Span]) -> int:
    """Return how many tool results at the start of `kept` lost their tool call.

    Truncating a history keeps a suffix of it, so the only tool results that can
    be cut off from the assistant turn that requested them are the ones at the
    very start of the kept part. Chat APIs reject such a result: OpenAI answers
    `messages with role 'tool' must be a response to a preceding message with
    'tool_calls'`, and Anthropic and Gemini refuse a tool result with no matching
    tool call. Tool results are detected with `_is_tool_result`.

    Args:
        kept (list[Span]): The kept suffix of the history, oldest first.

    Returns:
        int: The number of leading items of `kept` that are tool results.
    """
    count = 0
    while count < len(kept) and _is_tool_result(kept[count]):
        count += 1
    return count


def _estimate_tokens(item: Span, formatter: TemplateFormatter | None) -> int:
    """Return the estimated token count of one history item.

    Uses about 4 characters per token over the item as rendered by
    `formatter` (or `str(item)` without one). A `ModelOutputThunk` also
    counts its tool calls and reasoning text, which are not part of its
    rendered value: a reply that only calls tools renders as an empty
    string. Reasoning is counted whether or not the backend sends it back,
    which errs toward trimming more rather than overflowing the context.

    Args:
        item (Span): The history item to estimate.
        formatter (TemplateFormatter | None): The renderer for the bound model,
            or `None` if the context has no model.

    Returns:
        int: The estimated token count, at least 1.
    """
    length = len(formatter.print(item) if formatter is not None else str(item))
    if isinstance(item, ModelOutputThunk):
        for call in item.tool_calls or []:
            length += len(call.name) + len(json.dumps(dict(call.args), default=str))
        if item.thinking:
            length += len(item.thinking)
    return max(1, length // 4)


def _model_matches(model_id: str | ModelIdentifier | None, name: str | None) -> bool:
    """Return whether a reply's model name matches the context's model.

    A `ModelIdentifier` carries a different name per platform, so `name`
    matches if it equals any of them. If either side is unknown the
    match cannot be confirmed, and the result is `False`.

    Args:
        model_id (str | ModelIdentifier | None): The context's bound model.
        name (str | None): The model name recorded on the reply, from
            `generation.model`.

    Returns:
        bool: `True` if `name` is the context's model, otherwise `False`.
    """
    if model_id is None or name is None:
        return False
    if isinstance(model_id, str):
        return name == model_id
    return name in {
        model_id.hf_model_name,
        model_id.ollama_name,
        model_id.watsonx_name,
        model_id.mlx_name,
        model_id.openai_name,
        model_id.bedrock_name,
        model_id.bedrock_litellm_name,
    }
