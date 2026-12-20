# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from unittest.mock import MagicMock

import pytest

from mellea.backends.context_lengths import get_context_length
from mellea.backends.model_ids import (
    IBM_GRANITE_4_1_8B,
    META_LLAMA_3_3_70B,
    META_LLAMA_4_SCOUT_17B_16E_INSTRUCT,
    MISTRALAI_MISTRAL_0_3_7B,
    ModelIdentifier,
)
from mellea.backends.tools import MelleaTool
from mellea.core import (
    CBlock,
    Component,
    Context,
    ModelOutputThunk,
    ModelToolCall,
    Span,
    TemplateRepresentation,
)
from mellea.stdlib.context import ChatContext, SimpleContext, WindowCompactor


def context_construction(cls: type[Context], **kwargs):
    tree0 = cls(**kwargs)
    tree1 = tree0.add(CBlock("abc"))
    assert tree1.previous_node == tree0

    tree1a = tree0.add(CBlock("def"))
    assert tree1a.previous_node == tree0


def test_context_construction():
    context_construction(SimpleContext)
    # ChatContext defaults to compactor=None (no compaction), so the linked-list
    # shape is identical to the pre-compaction behaviour.
    context_construction(ChatContext)


def large_context_construction(cls: type[Context], **kwargs):
    root = cls(**kwargs)

    full_graph: Context = root
    for i in range(1000):
        full_graph = full_graph.add(CBlock(f"abc{i}"))

    all_data = full_graph.as_list()
    assert len(all_data) == 1000


def test_large_context_construction():
    large_context_construction(SimpleContext)
    # ChatContext now applies real compaction at add() time; pass a window
    # large enough that all 1000 components survive.
    large_context_construction(ChatContext, window_size=2000)


def test_render_view_for_simple_context():
    ctx = SimpleContext()
    for i in range(5):
        ctx = ctx.add(CBlock(f"a {i}"))
    assert len(ctx.as_list()) == 5, "Adding 5 items to context should result in 5 items"
    assert len(ctx.view_for_generation()) == 0, (  # type: ignore
        "Render size should be 0 -- NO HISTORY for SimpleContext"
    )


def test_render_view_for_chat_context():
    ctx = ChatContext(window_size=3)
    for i in range(5):
        ctx = ctx.add(CBlock(f"a {i}"))
    # Compaction is now applied at add() time, so as_list and view_for_generation
    # both reflect the sliding window of 3.
    assert len(ctx.as_list()) == 3, "WindowCompactor(3) should keep 3 items"
    assert len(ctx.view_for_generation()) == 3, "Render size should be 3"  # type: ignore


def test_actions_for_available_tools():
    ctx = ChatContext(window_size=3)
    ctx = ctx.add(CBlock("a"))
    ctx = ctx.add(CBlock("b"))

    for_generation = ctx.view_for_generation()
    assert for_generation is not None

    actions = ctx.actions_for_available_tools()
    assert actions is not None

    assert len(for_generation) == len(actions)
    for i in range(len(actions)):
        assert actions[i] == for_generation[i]


# ---------------------------------------------------------------------------
# get_context_length unit tests
# ---------------------------------------------------------------------------


def test_get_context_length_from_model_identifier_field():
    assert get_context_length(IBM_GRANITE_4_1_8B) == 131072


def test_get_context_length_returns_none_for_unknown_model_identifier():
    unknown = ModelIdentifier(hf_model_name="org/totally-unknown-model")
    assert get_context_length(unknown) is None


def test_get_context_length_from_raw_hf_string():
    assert get_context_length("mistralai/Mistral-7B-Instruct-v0.3") == 32768


def test_get_context_length_from_raw_ollama_string():
    assert get_context_length("mistral:7b") == 32768


def test_get_context_length_unknown_string():
    assert get_context_length("not-a-real-model") is None


def test_get_context_length_llama4_scout():
    assert get_context_length(META_LLAMA_4_SCOUT_17B_16E_INSTRUCT) == 10485760


# ---------------------------------------------------------------------------
# ChatContext constructor with model_id
# ---------------------------------------------------------------------------


def test_chat_context_model_id_constructor():
    ctx = ChatContext(model_id=IBM_GRANITE_4_1_8B)
    assert ctx.model_id is IBM_GRANITE_4_1_8B


def test_chat_context_existing_window_size_unchanged():
    ctx = ChatContext(window_size=3)
    for i in range(5):
        ctx = ctx.add(CBlock(f"item {i}"))
    assert len(ctx.view_for_generation()) == 3


def test_chat_context_default_no_model_id():
    ctx = ChatContext()
    assert ctx.model_id is None
    # `window_size` is sugar for a WindowCompactor; the default has none.
    assert ctx._compactor is None


# ---------------------------------------------------------------------------
# _bind_model
# ---------------------------------------------------------------------------


def test__bind_model_returns_new_root_context():
    ctx = ChatContext()
    bound = ctx._bind_model(IBM_GRANITE_4_1_8B)
    assert bound.model_id is IBM_GRANITE_4_1_8B
    assert bound.is_root_node


def test__bind_model_does_not_mutate_original():
    ctx = ChatContext()
    ctx._bind_model(IBM_GRANITE_4_1_8B)
    assert ctx.model_id is None


def test__bind_model_preserves_window_size():
    ctx = ChatContext(window_size=5, token_context_length_limit=200)
    bound = ctx._bind_model(IBM_GRANITE_4_1_8B)
    assert isinstance(bound._compactor, WindowCompactor)
    assert bound._compactor.size == 5
    assert bound._token_context_length_limit == 200


def test__bind_model_raises_on_non_root_context():
    ctx = ChatContext()
    ctx = ctx.add(CBlock("some history"))
    with pytest.raises(ValueError, match="_bind_model\\(\\) must be called on a root"):
        ctx._bind_model(IBM_GRANITE_4_1_8B)


# ---------------------------------------------------------------------------
# model_id propagates through add()
# ---------------------------------------------------------------------------


def test_model_id_propagates_through_add():
    ctx = ChatContext(model_id=IBM_GRANITE_4_1_8B)
    ctx = ctx.add(CBlock("hello"))
    ctx = ctx.add(CBlock("world"))
    assert ctx.model_id is IBM_GRANITE_4_1_8B


def test_model_id_propagates_through_bind_then_add():
    ctx = ChatContext()._bind_model(META_LLAMA_3_3_70B)
    for i in range(3):
        ctx = ctx.add(CBlock(f"msg {i}"))
    assert ctx.model_id is META_LLAMA_3_3_70B


# ---------------------------------------------------------------------------
# view_for_generation with model_id
# ---------------------------------------------------------------------------


def test_view_for_generation_model_bound_returns_full_history_when_under_limit():
    # 10 items is far below the 32768-token ceiling — full history returned.
    ctx = ChatContext(model_id=MISTRALAI_MISTRAL_0_3_7B)
    for i in range(10):
        ctx = ctx.add(CBlock(f"item {i}"))
    result = ctx.view_for_generation()
    assert len(result) == 10


def test_view_for_generation_model_bound_used_as_upper_bound():
    # A tiny context_length=10 triggers truncation; most recent items are retained.
    # Each "item N" renders to ~7 chars → cost = max(1, 7 // 4) = 1 token each.
    # Effective budget = int(10 * 0.75) = 7; fits the 7 most-recent items.
    tiny = ModelIdentifier(hf_model_name="org/tiny-model", context_length=10)
    ctx = ChatContext(model_id=tiny)
    for i in range(15):
        ctx = ctx.add(CBlock(f"item {i}"))
    result = ctx.view_for_generation()
    assert len(result) == 7
    assert str(result[-1]) == "item 14"


def test_view_for_generation_token_budget_drops_oldest():
    # Each item is a 100-char string → cost = 101 // 4 = 25 tokens.
    # context_length=130: effective budget = int(130 * 0.75) = 97.
    # Fits 3 items (75 tokens); the 4th would push spent to 100 > 97.
    tiny = ModelIdentifier(hf_model_name="org/tiny-model", context_length=130)
    ctx = ChatContext(model_id=tiny)
    for i in range(7):
        ctx = ctx.add(CBlock("x" * 100 + str(i)))  # 101 chars → cost 25
    result = ctx.view_for_generation()
    assert len(result) == 3
    # Newest items are kept.
    assert str(result[-1]).endswith("6")
    assert str(result[-2]).endswith("5")


def test_view_for_generation_explicit_window_size_beats_model():
    ctx = ChatContext(window_size=2, model_id=IBM_GRANITE_4_1_8B)
    for i in range(10):
        ctx = ctx.add(CBlock(f"item {i}"))
    result = ctx.view_for_generation()
    assert len(result) == 2


def test_view_for_generation_no_model_id_returns_full_history():
    ctx = ChatContext()
    for i in range(8):
        ctx = ctx.add(CBlock(f"item {i}"))
    result = ctx.view_for_generation()
    assert len(result) == 8


def test_view_for_generation_unknown_model_returns_full_history():
    unknown = ModelIdentifier(hf_model_name="org/unknown-model")
    ctx = ChatContext(model_id=unknown)
    for i in range(5):
        ctx = ctx.add(CBlock(f"item {i}"))
    result = ctx.view_for_generation()
    assert len(result) == 5


def test_view_for_generation_token_context_length_limit_truncates():
    # Each item is a 100-char string → cost = 101 // 4 = 25 tokens.
    # token_context_length_limit=130: effective budget = int(130 * 0.75) = 97.
    # Fits 3 items (75 tokens); the 4th would push spent to 100 > 97.
    ctx = ChatContext(token_context_length_limit=130)
    for i in range(7):
        ctx = ctx.add(CBlock("x" * 100 + str(i)))
    result = ctx.view_for_generation()
    assert len(result) == 3
    assert str(result[-1]).endswith("6")


def test_view_for_generation_token_budget_drops_tool_result_without_its_call(caplog):
    # Items: m0, call, result, m1, m2, each estimated at about 25-30 tokens.
    # A budget of 97 fits the newest three: result, m1, m2. Sending result
    # without the call that requested it is rejected by chat APIs, so it must
    # be dropped along with its call.
    from mellea.stdlib.components.chat import ToolMessage

    call = ModelToolCall(name="get_weather", func=MagicMock(), args={"city": "x" * 100})
    call.tool_call_id = "call_1"
    call_turn = ModelOutputThunk(value="", tool_calls=[call])
    result = ToolMessage(
        role="tool",
        content="r" * 100,
        tool_output="r" * 100,
        name=call.name,
        args=call.args,
        tool=call,
    )
    ctx = ChatContext(token_context_length_limit=130)
    for item in (
        CBlock("x" * 100 + "0"),
        call_turn,
        result,
        CBlock("x" * 100 + "1"),
        CBlock("x" * 100 + "2"),
    ):
        ctx = ctx.add(item)
    with caplog.at_level(logging.WARNING):
        view = ctx.view_for_generation()
    assert view is not None
    assert result not in view
    assert [str(v)[-1] for v in view] == ["1", "2"]
    # Newer items remain in the view, so this is not worth a warning.
    assert not [r for r in caplog.records if "tool result" in r.message]


def test_view_for_generation_token_budget_warns_when_newest_tool_results_dropped(
    caplog,
):
    # m0, call, result: the budget fits only the result, so the view ends up
    # without the tool output the model just asked for. That must be visible.
    from mellea.stdlib.components.chat import ToolMessage

    call = ModelToolCall(name="get_weather", func=MagicMock(), args={"city": "x" * 400})
    call.tool_call_id = "call_1"
    call_turn = ModelOutputThunk(value="", tool_calls=[call])
    result = ToolMessage(
        role="tool",
        content="r" * 40,
        tool_output="r" * 40,
        name=call.name,
        args=call.args,
        tool=call,
    )
    ctx = ChatContext(token_context_length_limit=60)
    for item in (CBlock("x" * 100), call_turn, result):
        ctx = ctx.add(item)
    with caplog.at_level(logging.WARNING):
        view = ctx.view_for_generation()
    assert view == []
    assert any(
        r.levelno == logging.WARNING and "tool result" in r.message
        for r in caplog.records
    )


class _ToolRoleComponent(Component[str]):
    """A non-`Message` component that serialises as a tool message."""

    def __init__(self, role: str | None = "tool"):
        self._role = role

    def parts(self) -> list[Span]:
        return []

    def format_for_llm(self) -> TemplateRepresentation:
        return TemplateRepresentation(
            obj=self, args={}, template="18C", role=self._role, tool_name="f"
        )

    def _parse(self, computed: ModelOutputThunk) -> str:
        return ""


def test_leading_orphan_tool_results_counts_tool_role_components():
    from mellea.stdlib.components.chat import Message
    from mellea.stdlib.context.chat import _leading_orphan_tool_results

    tool_msg = Message(role="tool", content="18C")
    assert (
        _leading_orphan_tool_results(
            [_ToolRoleComponent(), tool_msg, CBlock("next"), _ToolRoleComponent()]
        )
        == 2
    )
    assert _leading_orphan_tool_results([_ToolRoleComponent(role=None)]) == 0
    assert _leading_orphan_tool_results([_ToolRoleComponent(role="user")]) == 0


def test_view_for_generation_token_context_length_limit_beats_model():
    # Explicit token limit should override the model-derived one.
    # Model has a large context; token_context_length_limit=130 forces truncation.
    ctx = ChatContext(token_context_length_limit=130, model_id=IBM_GRANITE_4_1_8B)
    for i in range(7):
        ctx = ctx.add(CBlock("x" * 100 + str(i)))
    result = ctx.view_for_generation()
    assert len(result) == 3


def test_view_for_generation_window_size_beats_token_context_length_limit():
    # window_size wins over token_context_length_limit.
    ctx = ChatContext(window_size=2, token_context_length_limit=130)
    for i in range(7):
        ctx = ctx.add(CBlock("x" * 100 + str(i)))
    result = ctx.view_for_generation()
    assert len(result) == 2


def test_token_context_length_limit_propagates_through_add():
    ctx = ChatContext(token_context_length_limit=130)
    ctx = ctx.add(CBlock("hello"))
    assert ctx._token_context_length_limit == 130


def test_new_instance_preserves_token_context_length_limit():
    ctx = ChatContext(token_context_length_limit=130)
    for i in range(3):
        ctx = ctx.add(CBlock(f"msg {i}"))
    new_ctx = ctx.new_instance()
    assert new_ctx._token_context_length_limit == 130
    assert new_ctx.is_root_node


# ---------------------------------------------------------------------------
# reset_to_new and session.reset()
# ---------------------------------------------------------------------------


def test_reset_to_new_returns_empty_root():
    ctx = ChatContext(model_id=IBM_GRANITE_4_1_8B, window_size=3)
    for i in range(3):
        ctx = ctx.add(CBlock(f"msg {i}"))
    reset_ctx = ctx.reset_to_new()
    assert isinstance(reset_ctx, ChatContext)
    assert reset_ctx.is_root_node
    assert len(reset_ctx.as_list()) == 0


def test_reset_to_new_classmethod_does_not_preserve_config():
    # reset_to_new() is a classmethod — it returns a bare ChatContext() with
    # no compactor or model_id, regardless of the instance it's called on.
    ctx = ChatContext(model_id=IBM_GRANITE_4_1_8B, window_size=5)
    reset_ctx = ctx.reset_to_new()
    assert reset_ctx.model_id is None
    assert reset_ctx._compactor is None


def test_new_instance_preserves_model_id_and_window_size():
    ctx = ChatContext(
        model_id=IBM_GRANITE_4_1_8B, window_size=5, token_context_length_limit=200
    )
    for i in range(3):
        ctx = ctx.add(CBlock(f"msg {i}"))
    new_ctx = ctx.new_instance()
    assert new_ctx.model_id is IBM_GRANITE_4_1_8B
    assert isinstance(new_ctx._compactor, WindowCompactor)
    assert new_ctx._compactor.size == 5
    assert new_ctx._token_context_length_limit == 200


def test_session_reset_rebinds_model_id():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    ctx = ChatContext()
    session = MelleaSession(mock_backend, ctx)
    assert session.ctx.model_id is IBM_GRANITE_4_1_8B

    session.ctx = session.ctx.add(CBlock("some history"))
    session.reset()

    assert isinstance(session.ctx, ChatContext)
    assert session.ctx.model_id is IBM_GRANITE_4_1_8B
    assert len(session.ctx.as_list()) == 0


# ---------------------------------------------------------------------------
# MelleaSession auto-binding
# ---------------------------------------------------------------------------


def test_session_binds_model_id_to_chat_context():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    ctx = ChatContext()
    session = MelleaSession(mock_backend, ctx)
    assert isinstance(session.ctx, ChatContext)
    assert session.ctx.model_id is IBM_GRANITE_4_1_8B


def test_session_does_not_override_explicit_model_id():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    ctx = ChatContext(model_id=META_LLAMA_3_3_70B)
    session = MelleaSession(mock_backend, ctx)
    assert session.ctx.model_id is META_LLAMA_3_3_70B


def test_session_does_not_bind_for_simple_context():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    ctx = SimpleContext()
    session = MelleaSession(mock_backend, ctx)
    assert isinstance(session.ctx, SimpleContext)


def test_session_graceful_when_backend_has_no_model_id():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock(spec=[])  # no attributes at all
    ctx = ChatContext()
    session = MelleaSession(mock_backend, ctx)
    assert session.ctx.model_id is None


def test_session_does_not_bind_when_context_has_history():
    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    ctx = ChatContext()
    ctx = ctx.add(CBlock("pre-existing history"))
    session = MelleaSession(mock_backend, ctx)
    # Non-root context must not be auto-bound (would silently discard history).
    assert session.ctx.model_id is None
    assert len(session.ctx.as_list()) == 1


def test_get_context_length_litellm_prefixed_string():
    # LiteLLM prefixes model names with a provider slug, e.g. "ollama_chat/granite4.2:3b".
    # The stripped bare name should resolve to the correct context length.
    assert get_context_length("ollama_chat/granite4.2:3b") == 131072
    assert get_context_length("ollama/granite4.2:8b") == 131072
    # Multi-segment strip still resolves when the remainder is a known HF name.
    assert get_context_length("huggingface/ibm-granite/granite-4.2-3b") == 131072
    # Completely unknown prefix+name returns None.
    assert get_context_length("someprefix/not-a-real-model") is None


def test_clone_does_not_double_bind_replaced_root_context():
    from copy import copy

    from mellea.stdlib.session import MelleaSession

    mock_backend = MagicMock()
    mock_backend.model_id = IBM_GRANITE_4_1_8B
    session = MelleaSession(mock_backend, ChatContext())
    assert session.ctx.model_id is IBM_GRANITE_4_1_8B

    # User replaces ctx with a fresh unbound root — no model_id.
    session.ctx = ChatContext()
    assert session.ctx.model_id is None

    cloned = copy(session)
    # Clone must preserve the replaced (unbound) context, not re-bind from backend.
    assert cloned.ctx.model_id is None
    assert cloned.id != session.id  # fresh session ID


# ---------------------------------------------------------------------------
# _as_list_token_budget boundary and _build_table collision tests
# ---------------------------------------------------------------------------


def test_as_list_token_budget_fits_exactly():
    # Verify > vs >= boundary: an item whose cost equals the remaining budget
    # is INCLUDED (condition is `spent + cost > effective_budget`, so equality passes).
    # context_length=20 → effective = int(20 * 0.75) = 15.
    # Items of 8 chars → cost = max(1, 8 // 4) = 2 tokens each.
    # Seven items = 14 tokens ≤ 15 (all included); 8th = 16 > 15 (excluded).
    tiny = ModelIdentifier(hf_model_name="org/exact-fit-model", context_length=20)
    ctx = ChatContext(model_id=tiny)
    for _ in range(8):
        ctx = ctx.add(CBlock("abcdefgh"))  # 8 chars → cost 2
    result = ctx.view_for_generation()
    assert len(result) == 7


def test_build_table_raises_on_collision(monkeypatch):
    from mellea.backends.context_lengths import _build_table
    from mellea.backends.model_ids import ModelIdentifier

    colliding_a = ModelIdentifier(
        hf_model_name="shared/model-name", context_length=1024
    )
    colliding_b = ModelIdentifier(
        hf_model_name="shared/model-name", context_length=2048
    )

    import mellea.backends.model_ids as _m_module

    monkeypatch.setattr(_m_module, "COLLIDE_A", colliding_a, raising=False)
    monkeypatch.setattr(_m_module, "COLLIDE_B", colliding_b, raising=False)
    with pytest.raises(ValueError, match="context_length collision"):
        _build_table()


def test_context_add_and_retrieve_model_output_thunk():
    mot = ModelOutputThunk(value="model output")
    ctx = ChatContext().add(mot)
    assert mot in ctx.as_list()
    assert mot in ctx.view_for_generation()


# ---------------------------------------------------------------------------
# Measured token usage corrects the len // 4 estimate (issue #1319)
# ---------------------------------------------------------------------------
# Unless a test says otherwise, every item is 400 characters, so len // 4
# estimates it at 100 tokens, and the model's 520-token context gives a
# 390-token budget (int(520 * 0.75)).

_TINY = "org/tiny-model"


def _tiny(context_length=520):
    return ModelIdentifier(hf_model_name=_TINY, context_length=context_length)


def _block(char):
    return CBlock(char * 400)


def _measured_reply(total_tokens, receipt, action, *, value="r" * 400):
    # A reply as a backend leaves it: measured usage, the model that produced
    # it, and the record of what was sent (receipt + action).
    reply = ModelOutputThunk(value=value)
    reply.generation.usage = {"total_tokens": total_tokens}
    reply.generation.model = _TINY
    reply._call.context = receipt
    reply._call.action = action
    return reply


def _tool_call_reply(args_chars):
    # A reply that only calls a tool, so its rendered value is empty.
    def lookup(query: str) -> str:
        return query

    call = ModelToolCall(
        name="lookup",
        func=MelleaTool.from_callable(lookup, "lookup"),
        args={"query": "q" * args_chars},
    )
    return ModelOutputThunk(value="", tool_calls=[call])


def test_view_for_generation_measured_usage_drops_more_than_estimate():
    # The three items are estimated at 300 tokens, under the 390 budget.
    # The reply measures them at 600, twice the estimate, so each counts as
    # 200 and only the reply fits.
    q0, q1 = _block("a"), _block("b")
    reply = _measured_reply(600, [q0], q1)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply)
    assert ctx.view_for_generation() == [reply]


def test_view_for_generation_measured_usage_keeps_more_than_estimate():
    # Four items are estimated at 400 tokens, over the 390 budget, so the
    # plain estimate drops the oldest. The reply was generated from [q1] + q2
    # (q0 had already been trimmed) and measures those three items at 156
    # tokens against an estimate of 300. The ratio 0.52 applies to every
    # item, q0 included: 52 each, 208 in total, so all four fit.
    q0, q1, q2 = _block("a"), _block("b"), _block("c")
    reply = _measured_reply(156, [q1], q2)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(q2).add(reply)
    assert ctx.view_for_generation() == [q0, q1, q2, reply]


@pytest.mark.parametrize(
    "case",
    [
        "no_usage",
        "zero_usage",
        "other_model",
        "context_without_model",
        "no_receipt",
        "receipt_mismatch",
        "receipt_longer_than_history",
        "action_mismatch",
    ],
)
def test_view_for_generation_unverified_usage_falls_back_to_estimate(case):
    # Same setup as the test above, where the measured usage keeps all four
    # items. When the usage cannot be matched to these items, the plain
    # estimate (100 each, 400 in total) is used and the oldest item is dropped.
    q0, q1, q2 = _block("a"), _block("b"), _block("c")
    reply = _measured_reply(156, [q1], q2)
    ctx = ChatContext(model_id=_tiny())
    if case == "no_usage":
        reply.generation.usage = None
    elif case == "zero_usage":
        reply.generation.usage = {"total_tokens": 0}
    elif case == "other_model":
        reply.generation.model = "org/other-model"
    elif case == "context_without_model":
        ctx = ChatContext(token_context_length_limit=520)
    elif case == "no_receipt":
        reply._call.context = None
    elif case == "receipt_mismatch":
        reply._call.context = [q0]
    elif case == "receipt_longer_than_history":
        reply._call.context = [_block("z"), q0, q1]
    elif case == "action_mismatch":
        reply._call.action = q1
    ctx = ctx.add(q0).add(q1).add(q2).add(reply)
    assert ctx.view_for_generation() == [q1, q2, reply]


def test_view_for_generation_measured_usage_scales_items_after_reply():
    # q2 was added after the reply, so its size was never measured. The
    # ratio (600 measured / 300 estimated = 2) still applies to it: every
    # item counts as 200, and only q2 fits the 390-token budget. The plain
    # estimate would keep q1, the reply and q2 (300 tokens).
    q0, q1, q2 = _block("a"), _block("b"), _block("c")
    reply = _measured_reply(600, [q0], q1)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply).add(q2)
    assert ctx.view_for_generation() == [q2]


def test_view_for_generation_first_turn_measurement_is_not_used():
    # First turn: nothing was sent before the 3-token question, and the
    # reply is 2 tokens, but the measured 40 tokens is mostly fixed overhead
    # (system prompt, chat template). A ratio of 8 would cost each later
    # 100-token item at 800, over the whole 300-token budget
    # (int(400 * 0.75)), and drop everything. The measured items are under
    # the minimum size, so the plain estimate (205 in total) is used and
    # everything fits.
    question = CBlock("q" * 12)
    reply = _measured_reply(40, [], question, value="r" * 8)
    q1, q2 = _block("a"), _block("b")
    ctx = ChatContext(model_id=_tiny(400)).add(question).add(reply).add(q1).add(q2)
    assert ctx.view_for_generation() == [question, reply, q1, q2]


@pytest.mark.parametrize(
    ("measured", "expected"),
    [(450, 1.5), (3000, 2.0), (30, 0.5)],
    ids=["within_bounds", "clamped_high", "clamped_low"],
)
def test_usage_scale_is_clamped(measured, expected):
    # The reply covers three items estimated at 300 tokens. The ratio is
    # used as measured / 300 within 0.5 to 2.0, and clamped outside it.
    q0, q1 = _block("a"), _block("b")
    reply = _measured_reply(measured, [q0], q1)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply)
    assert ctx._usage_scale(ctx.as_list(), lambda i: 100) == expected


def test_usage_scale_without_the_reply_in_items_falls_back():
    # _usage_scale only looks at the items it is given, so a list without
    # the measured reply gives no correction instead of an error.
    q0, q1 = _block("a"), _block("b")
    reply = _measured_reply(600, [q0], q1)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply)
    assert ctx._usage_scale([], lambda i: 100) == 1.0
    assert ctx._usage_scale([q0, q1], lambda i: 100) == 1.0


@pytest.mark.parametrize(
    "invalid",
    [
        "other_model",
        "no_usage",
        "zero_usage",
        "no_receipt",
        "receipt_mismatch",
        "receipt_longer_than_history",
        "action_mismatch",
    ],
)
def test_usage_scale_skips_unverifiable_reply(invalid):
    # The newest measured reply fails a verification check, so the scan
    # continues to the older valid reply (ratio 156 / 300 = 0.52) instead of
    # disabling the correction for the rest of the conversation.
    q0, q1, q2 = _block("a"), _block("b"), _block("c")
    reply = _measured_reply(156, [q0], q1)
    newest = _measured_reply(450, [reply], q2)
    if invalid == "other_model":
        newest.generation.model = "org/other-model"
    elif invalid == "no_usage":
        newest.generation.usage = None
    elif invalid == "zero_usage":
        newest.generation.usage = {"total_tokens": 0}
    elif invalid == "no_receipt":
        newest._call.context = None
    elif invalid == "receipt_mismatch":
        newest._call.context = [q0]
    elif invalid == "receipt_longer_than_history":
        newest._call.context = [_block("z"), _block("y"), _block("x"), q2]
    elif invalid == "action_mismatch":
        newest._call.action = q0
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply).add(q2).add(newest)
    assert ctx._usage_scale(ctx.as_list(), lambda i: 100) == pytest.approx(0.52)


def test_usage_scale_skips_reply_with_undersized_measured_segment():
    # The newest reply verifies, but the segment it covers is too small for
    # a reliable ratio, so the scan falls through to the older reply (0.52).
    q0, q1 = _block("a"), _block("b")
    reply = _measured_reply(156, [q0], q1)
    small_action = CBlock("s" * 12)
    newest = _measured_reply(50, [], small_action, value="r" * 8)
    ctx = (
        ChatContext(model_id=_tiny())
        .add(q0)
        .add(q1)
        .add(reply)
        .add(small_action)
        .add(newest)
    )
    estimates = {0: 100, 1: 100, 2: 100, 3: 5, 4: 2}
    assert ctx._usage_scale(ctx.as_list(), lambda i: estimates[i]) == pytest.approx(
        0.52
    )


def test_usage_scale_prefers_newest_verifiable_reply():
    # Two valid measurements: the newest wins. The older reply measured
    # 156 / 300 (~0.52), the newer one 450 / 300 (1.5) — the scan returns 1.5.
    q0, q1, q2, q3 = _block("a"), _block("b"), _block("c"), _block("d")
    reply = _measured_reply(156, [q0], q1)
    newest = _measured_reply(450, [q2], q3)
    ctx = (
        ChatContext(model_id=_tiny())
        .add(q0)
        .add(q1)
        .add(reply)
        .add(q2)
        .add(q3)
        .add(newest)
    )
    assert ctx._usage_scale(ctx.as_list(), lambda i: 100) == 1.5


def test_usage_scale_returns_one_when_every_reply_is_unverifiable():
    # The newest reply has no receipt and the older one is from a different
    # model, so no usable measurement exists and the plain estimate stands.
    q0, q1, q2 = _block("a"), _block("b"), _block("c")
    reply = _measured_reply(156, [q0], q1)
    reply.generation.model = "org/other-model"
    newest = _measured_reply(450, [reply], q2)
    newest._call.context = None
    ctx = ChatContext(model_id=_tiny()).add(q0).add(q1).add(reply).add(q2).add(newest)
    assert ctx._usage_scale(ctx.as_list(), lambda i: 100) == 1.0


def test_view_for_generation_unusable_newest_reply_uses_older_measurement():
    # Six items at 100 estimated tokens each overflow the 390-token budget,
    # so the plain estimate would keep only the newest three. The newest
    # reply carries no receipt (a raw-path reply), but the scan continues to
    # the older reply's measurement: ratio 156 / 300 = 0.52 costs every item
    # at 52 and all six fit.
    q0, q1, q2, q3 = _block("a"), _block("b"), _block("c"), _block("d")
    reply = _measured_reply(156, [q0], q1)
    raw_reply = _measured_reply(450, [q2], q3)
    raw_reply._call.context = None
    ctx = ChatContext(model_id=_tiny())
    for item in (q0, q1, reply, q2, q3, raw_reply):
        ctx = ctx.add(item)
    assert ctx.view_for_generation() == ctx.as_list()


def test_estimate_tokens_counts_tool_calls_and_reasoning():
    from mellea.stdlib.context.chat import _estimate_tokens

    # A tool-call-only reply renders as "", but its call is still sent.
    tool_reply = _tool_call_reply(400)
    call_chars = len("lookup") + len(json.dumps({"query": "q" * 400}))
    assert _estimate_tokens(tool_reply, None) == call_chars // 4

    thinking_reply = ModelOutputThunk(value="a" * 40)
    thinking_reply.thinking = "t" * 400
    assert _estimate_tokens(thinking_reply, None) == 110


def test_view_for_generation_tool_call_replies_are_estimated():
    # tool0 (inside the measured items) and tool1 (after the reply) only call
    # tools, so their text is empty, but each call is about 104 tokens. With
    # those counted, the reply's 404 measured tokens match the estimate
    # (ratio 1.0). Newest first, tool1, the reply and q1 fit the 390 budget
    # (304) and tool0 does not. Costed at 1 token each, the tool calls would
    # inflate the ratio and let everything in, overfilling the context.
    q0, q1 = _block("a"), _block("b")
    tool0, tool1 = _tool_call_reply(400), _tool_call_reply(400)
    reply = _measured_reply(404, [q0, tool0], q1)
    ctx = ChatContext(model_id=_tiny()).add(q0).add(tool0).add(q1).add(reply)
    ctx = ctx.add(tool1)
    from mellea.formatters import TemplateFormatter
    from mellea.stdlib.context.chat import _estimate_tokens

    items = ctx.as_list()
    formatter = TemplateFormatter(_tiny())
    scale = ctx._usage_scale(items, lambda i: _estimate_tokens(items[i], formatter))
    assert scale == pytest.approx(1.0)
    assert ctx.view_for_generation() == [q1, reply, tool1]


@pytest.mark.parametrize(
    ("model_id", "name", "expected"),
    [
        ("granite4:micro", "granite4:micro", True),
        ("granite4:micro", "granite4:small", False),
        (ModelIdentifier(hf_model_name="org/m", ollama_name="m:7b"), "m:7b", True),
        (ModelIdentifier(hf_model_name="org/m", ollama_name="m:7b"), "org/m", True),
        (ModelIdentifier(hf_model_name="org/m"), "org/other", False),
        (None, "org/m", False),
        (ModelIdentifier(hf_model_name="org/m"), None, False),
    ],
)
def test_model_matches(model_id, name, expected):
    from mellea.stdlib.context.chat import _model_matches

    assert _model_matches(model_id, name) is expected


if __name__ == "__main__":
    pytest.main([__file__])
