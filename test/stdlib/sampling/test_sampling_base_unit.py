# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for sampling/base.py static repair() logic — no backend required."""

import asyncio
from unittest.mock import Mock

import pytest

from mellea.core import (
    CBlock,
    ComputedModelOutputThunk,
    Context,
    GenerateLog,
    ModelOutputThunk,
    PartialValidationResult,
    Requirement,
    ValidationResult,
)
from mellea.stdlib import functional as mfuncs
from mellea.stdlib.components import Instruction, Message
from mellea.stdlib.context import ChatContext, SimpleContext
from mellea.stdlib.sampling import MultiTurnStrategy, RejectionSamplingStrategy
from mellea.stdlib.sampling.base import (
    BaseSamplingStrategy,
    RepairTemplateStrategy,
    _SamplingResultSlice,
)

# --- BaseSamplingStrategy.repair ---


def _val(passed: bool, reason: str | None = None) -> ValidationResult:
    return ValidationResult(result=passed, reason=reason)


def test_repair_instruction_builds_repair_string():
    ins = Instruction(description="Write a poem", requirements=["be concise"])
    req = Requirement(description="be concise")
    old_ctx = ChatContext()
    new_ctx = ChatContext()

    action, ctx = RepairTemplateStrategy.repair(
        old_ctx=old_ctx,
        new_ctx=new_ctx,
        past_actions=[ins],
        past_results=[
            ComputedModelOutputThunk(thunk=ModelOutputThunk(value="long text"))
        ],
        past_val=[[(req, _val(False, reason="Output was too long"))]],
    )
    assert isinstance(action, Instruction)
    assert action._repair_string is not None
    assert "Output was too long" in action._repair_string
    assert ctx is old_ctx


def test_repair_uses_req_description_when_no_reason():
    ins = Instruction(description="task")
    req = Requirement(description="must be brief")
    old_ctx = ChatContext()

    action, _ = RepairTemplateStrategy.repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[ComputedModelOutputThunk(thunk=ModelOutputThunk(value="x"))],
        past_val=[[(req, _val(False))]],
    )
    assert "must be brief" in action._repair_string


def test_repair_non_instruction_returns_same_action():
    msg = Message("user", "hello")
    old_ctx = ChatContext()

    action, ctx = RepairTemplateStrategy.repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[msg],
        past_results=[ComputedModelOutputThunk(thunk=ModelOutputThunk(value="x"))],
        past_val=[[]],
    )
    assert action is msg
    assert ctx is old_ctx


def test_repair_multiple_failures_all_listed():
    ins = Instruction(description="task")
    r1 = Requirement(description="be short")
    r2 = Requirement(description="be polite")
    old_ctx = ChatContext()

    action, _ = RepairTemplateStrategy.repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[ComputedModelOutputThunk(thunk=ModelOutputThunk(value="x"))],
        past_val=[[(r1, _val(False, "too long")), (r2, _val(False, "rude tone"))]],
    )
    assert "too long" in action._repair_string
    assert "rude tone" in action._repair_string


def test_repair_passed_requirements_excluded():
    ins = Instruction(description="task")
    r_pass = Requirement(description="format ok")
    r_fail = Requirement(description="content wrong")
    old_ctx = ChatContext()

    action, _ = RepairTemplateStrategy.repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[ComputedModelOutputThunk(thunk=ModelOutputThunk(value="x"))],
        past_val=[[(r_pass, _val(True)), (r_fail, _val(False, "incorrect"))]],
    )
    assert "format ok" not in action._repair_string
    assert "incorrect" in action._repair_string


# --- BaseSamplingStrategy.stream_repair ---


def _pvr(reason: str | None = None) -> PartialValidationResult:
    return PartialValidationResult("fail", reason=reason)


def test_stream_repair_rejection_regenerates_same_action():
    ins = Instruction(description="task")
    req = Requirement(description="be concise")
    old_ctx = ChatContext()

    action, ctx = RejectionSamplingStrategy.stream_repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[None],
        past_stream_val=[[(req, _pvr("too long"))]],
    )
    assert action is ins
    assert ctx is old_ctx


def test_stream_repair_template_builds_repair_string():
    ins = Instruction(description="Write a poem", requirements=["be concise"])
    req = Requirement(description="be concise")
    old_ctx = ChatContext()

    action, ctx = RepairTemplateStrategy.stream_repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[None],
        past_stream_val=[[(req, _pvr("Output was too long"))]],
    )
    assert isinstance(action, Instruction)
    assert action._repair_string is not None
    assert "Output was too long" in action._repair_string
    assert ctx is old_ctx


def test_stream_repair_template_uses_req_description_when_no_reason():
    ins = Instruction(description="task")
    req = Requirement(description="must be brief")

    action, _ = RepairTemplateStrategy.stream_repair(
        old_ctx=ChatContext(),
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[None],
        past_stream_val=[[(req, _pvr())]],
    )
    assert "must be brief" in action._repair_string


def test_stream_repair_template_non_instruction_returns_same_action():
    msg = Message("user", "hello")
    old_ctx = ChatContext()

    action, ctx = RepairTemplateStrategy.stream_repair(
        old_ctx=old_ctx,
        new_ctx=ChatContext(),
        past_actions=[msg],
        past_results=[None],
        past_stream_val=[[]],
    )
    assert action is msg
    assert ctx is old_ctx


def test_stream_repair_template_multiple_failures_all_listed():
    ins = Instruction(description="task")
    r1 = Requirement(description="be short")
    r2 = Requirement(description="be polite")

    action, _ = RepairTemplateStrategy.stream_repair(
        old_ctx=ChatContext(),
        new_ctx=ChatContext(),
        past_actions=[ins],
        past_results=[None],
        past_stream_val=[[(r1, _pvr("too long")), (r2, _pvr("rude tone"))]],
    )
    assert "too long" in action._repair_string
    assert "rude tone" in action._repair_string


def test_stream_repair_base_default_raises_not_implemented():
    class CustomStrategy(BaseSamplingStrategy):
        @staticmethod
        def repair(old_ctx, new_ctx, past_actions, past_results, past_val):
            return past_actions[-1], old_ctx

        @staticmethod
        def select_from_failure(sampled_actions, sampled_results, sampled_val):
            return 0

    # Implementing only repair + select_from_failure is enough to construct and
    # use a strategy without streaming; stream_repair is opt-in.
    strategy = CustomStrategy(loop_budget=2)
    with pytest.raises(NotImplementedError):
        strategy.stream_repair(
            ChatContext(), ChatContext(), [Instruction("task")], [None], [[]]
        )


def test_stream_repair_multi_turn_builds_feedback_message():
    ins = Instruction(description="task")
    req = Requirement(description="be brief")
    new_ctx = ChatContext()

    action, ctx = MultiTurnStrategy.stream_repair(
        old_ctx=ChatContext(),
        new_ctx=new_ctx,
        past_actions=[ins],
        past_results=[None],
        past_stream_val=[[(req, _pvr("ran too long"))]],
    )
    assert isinstance(action, Message)
    assert "ran too long" in action.content
    assert ctx is new_ctx


# --- concurrency_budget integration tests (mocked backend) ---


@pytest.fixture(scope="function")
def mocked_context_backend():
    """Backend whose generate_from_context sleeps then returns a mocked thunk."""
    backend = Mock()

    async def mock_generate(*args, **kwargs):
        # Mirrors how BaseSamplingStrategy._subsample_iteration calls it: action
        # is positional; ctx + others are keyword.
        action = args[0] if args else kwargs["action"]
        ctx = kwargs["ctx"]
        await asyncio.sleep(0.05)
        output = ModelOutputThunk("mocked")
        output._generate_log = GenerateLog()
        return output, ctx.add(action).add(output)

    backend.generate_from_context = mock_generate
    return backend


async def test_rejection_sampling_with_concurrency_early_success(
    mocked_context_backend,
):
    """With concurrency, sampling stops once any subsample succeeds.

    Validation passes only on every 5th call, so the 5th request succeeds
    and the strategy must stop before exhausting the 9-request budget.
    """
    validation_counter = 0

    def sometimes_pass(_ctx: Context) -> ValidationResult:
        nonlocal validation_counter
        validation_counter += 1
        return ValidationResult(validation_counter % 5 == 0)

    sometimes_pass_req = Requirement("sometimes_pass", validation_fn=sometimes_pass)

    loop_budget = 3
    concurrency_budget = 3
    strategy = RejectionSamplingStrategy(
        loop_budget=loop_budget, concurrency_budget=concurrency_budget
    )

    result = await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[sometimes_pass_req],
    )

    # The 5th validation call is the first to succeed, so at least 5 slices
    # must be observed; the strategy must also stop before exhausting the
    # full 9-request budget.
    assert 5 <= len(result.sample_actions) < loop_budget * concurrency_budget, (
        "early success should occur on/after the 5th call but before exhausting the budget"
    )


async def test_subsample_iteration_ends_after_success(mocked_context_backend):
    """The async generator must emit exactly one slice and then StopAsyncIteration."""
    always_pass = Requirement(
        "always pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )

    strategy = RejectionSamplingStrategy(loop_budget=5, concurrency_budget=5)

    generator = strategy._subsample_iteration(
        subsample_index=0,
        iterations=2,
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_pass],
        sampling_id="test-sampling-id",
    )

    first = await generator.__anext__()
    assert isinstance(first, _SamplingResultSlice)
    assert first.success is True

    with pytest.raises(StopAsyncIteration):
        await generator.__anext__()


async def test_repair_strategy_with_concurrency(mocked_context_backend):
    """All slices are produced when every requirement fails, and the last
    iteration's action carries a repair string.
    """
    always_fail = Requirement(
        "always fail", validation_fn=lambda _ctx: ValidationResult(result=False)
    )

    loop_budget = 5
    concurrency_budget = 5
    strategy = RepairTemplateStrategy(
        loop_budget=loop_budget, concurrency_budget=concurrency_budget
    )

    result = await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_fail],
    )

    assert len(result.sample_actions) == loop_budget * concurrency_budget, (
        "forced failures should exhaust the full loop * concurrency budget"
    )
    last_ctx = result.sample_contexts[-1]
    first_node = last_ctx.view_for_generation()[0]  # type: ignore[union-attr]
    assert first_node._repair_string is not None, (
        "last batch of retries should carry a repair_string with RepairTemplateStrategy"
    )


async def test_multi_turn_strategy_with_concurrency(mocked_context_backend):
    """MultiTurnStrategy with concurrency: budget exhausted, last context is 2*loop_budget long."""
    always_fail = Requirement(
        "always fail", validation_fn=lambda _ctx: ValidationResult(result=False)
    )

    loop_budget = 2
    concurrency_budget = 3
    strategy = MultiTurnStrategy(
        loop_budget=loop_budget, concurrency_budget=concurrency_budget
    )

    result = await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_fail],
    )

    assert len(result.sample_actions) == loop_budget * concurrency_budget, (
        "forced failures should exhaust the full loop * concurrency budget"
    )
    last_ctx = result.sample_contexts[-1]
    assert len(last_ctx.view_for_generation()) == loop_budget * 2, (  # type: ignore[union-attr]
        "MultiTurnStrategy: last context should be 2*loop_budget long after repair"
    )


# --- validation_ctx is actually used (issues #426, #668) ---


def _ctx_capturing_requirement() -> tuple[Requirement, list[Context]]:
    """A passing requirement that records every context it is validated over."""
    seen: list[Context] = []

    def capture(ctx: Context) -> ValidationResult:
        seen.append(ctx)
        return ValidationResult(result=True)

    return Requirement("capture", validation_fn=capture), seen


async def test_explicit_validation_ctx_is_used_for_validation(mocked_context_backend):
    """An explicit `validation_ctx` — not the generation context — is validated over.

    Regression test for #668: `validation_ctx` was accepted, defaulted, and threaded
    through the strategy, then never passed to `avalidate`.
    """
    req, seen = _ctx_capturing_requirement()
    validation_ctx = ChatContext().add(Message("user", "VALIDATION MARKER"))

    await RejectionSamplingStrategy(loop_budget=1).sample(
        action=Instruction(description="write something"),
        context=ChatContext().add(Message("user", "GENERATION MARKER")),
        backend=mocked_context_backend,
        requirements=[req],
        validation_ctx=validation_ctx,
    )

    assert len(seen) == 1
    rendered = [str(node) for node in seen[0].as_list()]
    assert any("VALIDATION MARKER" in r for r in rendered), (
        "the caller's validation context must reach the requirement"
    )
    assert not any("GENERATION MARKER" in r for r in rendered), (
        "the generation context must not leak into an explicit validation context"
    )
    assert seen[0].last_output() is not None, (
        "the sampled output is appended so it is the validation target"
    )


async def test_validation_ctx_defaults_to_post_generation_context(
    mocked_context_backend,
):
    """Without `validation_ctx`, each attempt validates over its own post-generation context."""
    req, seen = _ctx_capturing_requirement()

    result = await RejectionSamplingStrategy(loop_budget=1).sample(
        action=Instruction(description="write something"),
        context=ChatContext().add(Message("user", "GENERATION MARKER")),
        backend=mocked_context_backend,
        requirements=[req],
    )

    assert len(seen) == 1
    # ComputedModelOutputThunk reassigns __class__ in place, so the sampled result *is*
    # the thunk already in the post-generation context -- `avalidate` appends nothing.
    assert seen[0] is result.sample_contexts[0], (
        "validation should run over the attempt's post-generation context unchanged"
    )
    assert seen[0].last_output() is result.result, (
        "the validation target is the generation under judgement"
    )
    rendered = [str(node) for node in seen[0].as_list()]
    assert any("GENERATION MARKER" in r for r in rendered)


async def test_validation_ctx_sees_the_output_in_its_generation_view(
    mocked_context_backend,
):
    """The judged output must be visible to the model, not just present in `as_list()`.

    This is what makes adapter-backed requirement checking work: `_generate_from_intrinsic`
    builds its conversation from `view_for_generation()`, which was empty under the old
    throwaway `SimpleContext`.
    """
    req, seen = _ctx_capturing_requirement()

    result = await RejectionSamplingStrategy(loop_budget=1).sample(
        action=Instruction(description="write something"),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[req],
    )

    view = seen[0].view_for_generation()
    assert view is not None and len(view) > 0, (
        "the validation context must render something for the model"
    )
    assert result.result in view, (
        "the generation under judgement must appear in the validation context's generation view"
    )


# --- Constructor validation ---


def test_loop_budget_must_be_positive():
    with pytest.raises(ValueError, match="Loop budget"):
        RejectionSamplingStrategy(loop_budget=0)


def test_concurrency_budget_must_be_positive():
    with pytest.raises(ValueError, match="Concurrency budget"):
        RejectionSamplingStrategy(concurrency_budget=0)


# --- Global vs per-call requirements ---


async def test_global_and_per_call_requirements_are_merged(mocked_context_backend):
    """Strategy-level and per-call requirements are both evaluated."""
    global_req_calls = 0
    per_call_req_calls = 0

    def global_validator(_ctx: Context) -> ValidationResult:
        nonlocal global_req_calls
        global_req_calls += 1
        return ValidationResult(result=True)

    def per_call_validator(_ctx: Context) -> ValidationResult:
        nonlocal per_call_req_calls
        per_call_req_calls += 1
        return ValidationResult(result=True)

    global_req = Requirement("global", validation_fn=global_validator)
    per_call_req = Requirement("per_call", validation_fn=per_call_validator)

    strategy = RejectionSamplingStrategy(loop_budget=1, requirements=[global_req])

    await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[per_call_req],
    )

    assert global_req_calls == 1, "global requirement should be evaluated"
    assert per_call_req_calls == 1, "per-call requirement should be evaluated"


async def test_merged_requirements_dedup_shared_instance(mocked_context_backend):
    """A requirement set on both the strategy and the call is evaluated once."""
    shared_req_calls = 0

    def shared_validator(_ctx: Context) -> ValidationResult:
        nonlocal shared_req_calls
        shared_req_calls += 1
        return ValidationResult(result=True)

    shared_req = Requirement("shared", validation_fn=shared_validator)

    strategy = RejectionSamplingStrategy(loop_budget=1, requirements=[shared_req])

    await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[shared_req],
    )

    assert shared_req_calls == 1, (
        "a requirement in both lists must be deduplicated and evaluated once"
    )


# --- Drain on early success: no slices lost ---


async def test_early_success_does_not_lose_in_flight_slices(mocked_context_backend):
    """On early success the result should still contain at least the successful slice.

    The drain in the finally block is best-effort; this test guards against the
    regression where the sentinel/cancellation logic silently dropped the winning
    slice itself.
    """
    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=4)

    result = await strategy.sample(
        action=Instruction(description=""),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_pass],
    )

    assert result.success is True
    assert len(result.sample_generations) >= 1, (
        "the winning slice must be retained even after producer cancellation"
    )


# --- Backend errors are surfaced, not swallowed ---


async def test_backend_exception_is_reraised_when_no_slices():
    """A backend generation error should propagate when no generate request was successful."""

    class _BackendGenerateException(RuntimeError):
        pass

    backend = Mock()

    async def raising_generate(*_args, **_kwargs):
        raise _BackendGenerateException("backend failed")

    backend.generate_from_context = raising_generate

    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=1, concurrency_budget=1)

    with pytest.raises(_BackendGenerateException, match="backend failed"):
        await strategy.sample(
            action=Instruction(description=""),
            context=ChatContext(),
            backend=backend,
            requirements=[always_pass],
        )


async def test_backend_exception_with_concurrency_propagates():
    """With concurrency_budget > 1, a backend error in every subsample still propagates."""

    class _BackendGenerateException(RuntimeError):
        pass

    backend = Mock()

    async def raising_generate(*_args, **_kwargs):
        raise _BackendGenerateException("concurrent boom")

    backend.generate_from_context = raising_generate

    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=3)

    with pytest.raises(_BackendGenerateException, match="concurrent boom"):
        await strategy.sample(
            action=Instruction(description=""),
            context=ChatContext(),
            backend=backend,
            requirements=[always_pass],
        )


async def test_backend_exception_does_not_mask_concurrent_success():
    """If one subsample raises but another produces a successful slice, sample()
    should return the success rather than re-raising.

    The re-raise path only fires when no slices made it through; a real success
    from a sibling subsample must not be masked by a peer's backend error.
    """

    class _BackendGenerateException(RuntimeError):
        pass

    call_count = 0
    backend = Mock()

    async def sometimes_raising_generate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # First call raises; subsequent calls return a normal successful generation.
        # Sleep a touch so the raising producer has a chance to fail before the
        # other subsample yields its slice.
        if call_count == 1:
            await asyncio.sleep(0.01)
            raise _BackendGenerateException("first call failed")
        await asyncio.sleep(0.05)
        action = args[0] if args else kwargs["action"]
        ctx = kwargs["ctx"]
        output = ModelOutputThunk("mocked")
        output._generate_log = GenerateLog()
        return output, ctx.add(action).add(output)

    backend.generate_from_context = sometimes_raising_generate

    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=1, concurrency_budget=3)

    try:
        result = await strategy.sample(
            action=Instruction(description=""),
            context=ChatContext(),
            backend=backend,
            requirements=[always_pass],
        )
    except _BackendGenerateException:
        pytest.fail(
            "subsample peer raised an exception and prevented a successful sample from being returned"
        )

    assert result.success is True, (
        "subsample peer raised an exception and prevented result from being successful"
    )
    assert len(result.sample_generations) >= 1


# --- Sampling over non-Component actions (issue #356) ---


async def test_sampling_over_cblock_action_does_not_raise(mocked_context_backend):
    """A CBlock action has no `.parse`; sampling must fall back to `result.value`.

    Regression test for #356: previously `action.parse(result)` raised
    `AttributeError: 'CBlock' object has no attribute 'parse'`.
    """
    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=1)

    result = await strategy.sample(
        action=CBlock("What is 1+1?"),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_pass],
    )

    assert result.success is True
    # parsed_repr falls back to the raw model value for non-Component actions.
    assert result.result.parsed_repr == "mocked"


async def test_sampling_over_mot_action_does_not_raise(mocked_context_backend):
    """A ModelOutputThunk action also lacks `.parse`; sampling must not raise."""
    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=1)

    result = await strategy.sample(
        action=ModelOutputThunk("prior output"),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_pass],
    )

    assert result.success is True
    assert result.result.parsed_repr == "mocked"


async def test_sampling_over_cblock_action_failing_requirement_does_not_raise(
    mocked_context_backend,
):
    """A failing requirement over a CBlock must exercise the repair/append path.

    The always-pass cases above only cover the happy path. When validation
    fails, the strategy appends `next_action` to `sampled_actions` and calls
    `repair` on the non-Component action (the sites carrying
    `type: ignore[arg-type]`). This must exhaust the budget and return a
    failed result rather than raising.
    """
    always_fail = Requirement(
        "always_fail", validation_fn=lambda _ctx: ValidationResult(result=False)
    )
    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=1)

    result = await strategy.sample(
        action=CBlock("What is 1+1?"),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_fail],
    )

    assert result.success is False
    # Even on the failure path, parsed_repr falls back to the raw model value.
    assert result.result.parsed_repr == "mocked"


# --- MultiTurnStrategy requires ChatContext up front (#1841) ---


def _counting_backend() -> Mock:
    """Backend that counts generate_from_context calls and echoes the context."""
    backend = Mock()
    backend.calls = 0

    async def mock_generate(*args, **kwargs):
        backend.calls += 1
        action = args[0] if args else kwargs["action"]
        output = ModelOutputThunk("mocked")
        output._generate_log = GenerateLog()
        return output, kwargs["ctx"].add(action).add(output)

    backend.generate_from_context = mock_generate
    return backend


_ALWAYS_FAIL = Requirement(
    "always_fail",
    validation_fn=lambda _ctx: ValidationResult(result=False, reason="nope"),
)


async def test_multi_turn_simple_context_raises_before_any_generation():
    backend = _counting_backend()
    with pytest.raises(TypeError) as exc_info:
        await mfuncs.aact(
            Instruction(description="x"),
            SimpleContext(),
            backend,
            requirements=[],
            strategy=MultiTurnStrategy(loop_budget=3, concurrency_budget=2),
            return_sampling_results=True,
        )
    assert backend.calls == 0
    message = str(exc_info.value)
    assert "MultiTurnStrategy" in message
    assert "SimpleContext" in message
    assert "MelleaSession(backend, ChatContext())" in message
    assert "loop_budget=1" in message


@pytest.mark.parametrize(
    "repair", [MultiTurnStrategy.repair, MultiTurnStrategy.stream_repair]
)
def test_multi_turn_repair_requires_new_chat_context(repair):
    with pytest.raises(TypeError, match="SimpleContext"):
        repair(ChatContext(), SimpleContext(), [], [], [[]])


async def test_multi_turn_loop_budget_one_does_not_need_chat_context():
    backend = _counting_backend()
    result = await MultiTurnStrategy(loop_budget=1).sample(
        Instruction(description="x"),
        context=SimpleContext(),
        backend=backend,
        requirements=[_ALWAYS_FAIL],
    )
    assert result.success is False
    assert len(result.sample_generations) == 1
    assert backend.calls == 1


async def test_multi_turn_chat_context_runs_full_repair_loop():
    backend = _counting_backend()
    result = await MultiTurnStrategy(loop_budget=3).sample(
        Instruction(description="x"),
        context=ChatContext(),
        backend=backend,
        requirements=[_ALWAYS_FAIL],
    )
    assert len(result.sample_generations) == 3
    assert backend.calls == 3
    repair_action = result.sample_actions[1]
    assert isinstance(repair_action, Message)
    assert "nope" in repair_action.content


async def test_multi_turn_accepts_chat_context_subclass():
    class MyChatContext(ChatContext):
        pass

    backend = _counting_backend()
    result = await MultiTurnStrategy(loop_budget=2).sample(
        Instruction(description="x"),
        context=MyChatContext(),
        backend=backend,
        requirements=[_ALWAYS_FAIL],
    )
    assert backend.calls == 2
    assert len(result.sample_generations) == 2


@pytest.mark.parametrize(
    "strategy_cls", [RejectionSamplingStrategy, RepairTemplateStrategy]
)
async def test_other_strategies_still_accept_simple_context(strategy_cls):
    backend = _counting_backend()
    result = await strategy_cls(loop_budget=3).sample(
        Instruction(description="x"),
        context=SimpleContext(),
        backend=backend,
        requirements=[_ALWAYS_FAIL],
    )
    assert len(result.sample_generations) == 3
    assert backend.calls == 3


# --- Subsample exception recording (#1896) ---


async def test_subsample_exception_after_failed_attempt_is_recorded_and_logged(caplog):
    """When attempt 1 fails validation and attempt 2 raises, return failed result with exception recorded."""
    calls = 0
    backend = Mock()

    async def fail_then_raise(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            action = args[0] if args else kwargs["action"]
            output = ModelOutputThunk("attempt 1")
            output._generate_log = GenerateLog()
            return output, kwargs["ctx"].add(action).add(output)
        raise ConnectionError("backend dropped connection")

    backend.generate_from_context = fail_then_raise

    strategy = RejectionSamplingStrategy(loop_budget=3, concurrency_budget=1)
    with caplog.at_level("WARNING"):
        result = await strategy.sample(
            action=Instruction(description="x"),
            context=ChatContext(),
            backend=backend,
            requirements=[_ALWAYS_FAIL],
            show_progress=False,
        )

    assert result.success is False
    assert len(result.sample_generations) == 1
    assert calls == 2  # branch stopped after raising; attempt 3 was not run
    assert len(result.exceptions) == 1
    assert isinstance(result.exceptions[0], ConnectionError)
    assert "backend dropped connection" in str(result.exceptions[0])
    assert "backend dropped connection" in caplog.text


async def test_concurrent_subsample_exception_recorded_when_other_branch_succeeds(
    caplog,
):
    """When one concurrent branch raises and another succeeds, return success and record the exception."""
    calls = 0
    backend = Mock()

    async def one_raises_one_succeeds(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0.01)
            raise ConnectionError("branch 1 failed")
        await asyncio.sleep(0.05)
        action = args[0] if args else kwargs["action"]
        output = ModelOutputThunk("good")
        output._generate_log = GenerateLog()
        return output, kwargs["ctx"].add(action).add(output)

    backend.generate_from_context = one_raises_one_succeeds

    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    strategy = RejectionSamplingStrategy(loop_budget=1, concurrency_budget=2)

    with caplog.at_level("WARNING"):
        result = await strategy.sample(
            action=Instruction(description="x"),
            context=ChatContext(),
            backend=backend,
            requirements=[always_pass],
            show_progress=False,
        )

    assert result.success is True
    assert len(result.exceptions) == 1
    assert isinstance(result.exceptions[0], ConnectionError)
    assert "branch 1 failed" in caplog.text


async def test_concurrent_subsample_exception_recorded_when_other_branch_exhausts_budget():
    """When one concurrent branch raises and another exhausts budget without success, record the exception."""
    calls = 0
    backend = Mock()

    async def one_raises_one_fails(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("branch 1 error")
        action = args[0] if args else kwargs["action"]
        output = ModelOutputThunk(f"attempt {calls}")
        output._generate_log = GenerateLog()
        return output, kwargs["ctx"].add(action).add(output)

    backend.generate_from_context = one_raises_one_fails

    strategy = RejectionSamplingStrategy(loop_budget=2, concurrency_budget=2)
    result = await strategy.sample(
        action=Instruction(description="x"),
        context=ChatContext(),
        backend=backend,
        requirements=[_ALWAYS_FAIL],
        show_progress=False,
    )

    assert result.success is False
    assert len(result.sample_generations) == 2
    assert len(result.exceptions) == 1
    assert isinstance(result.exceptions[0], ConnectionError)


async def test_sampling_result_exceptions_empty_when_no_errors(mocked_context_backend):
    """SamplingResult.exceptions is an empty list when no subsample raises."""
    always_pass = Requirement(
        "always_pass", validation_fn=lambda _ctx: ValidationResult(result=True)
    )
    result = await RejectionSamplingStrategy(loop_budget=1).sample(
        action=Instruction(description="x"),
        context=ChatContext(),
        backend=mocked_context_backend,
        requirements=[always_pass],
        show_progress=False,
    )
    assert result.success is True
    assert result.exceptions == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
