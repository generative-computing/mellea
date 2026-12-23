# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base Sampling Strategies.

Sampling strategies control how Mellea handles validation failures during generation:

- **RejectionSamplingStrategy**: Simple retry with the same prompt. Best for non-deterministic
  failures where the same instruction might succeed on retry.

- **RepairTemplateStrategy**: Single-turn repair by modifying the instruction with validation
  feedback. Adds failure reasons to the instruction and retries. Best for simple tasks where
  feedback can be incorporated into the instruction.

- **MultiTurnStrategy**: Multi-turn conversational repair (requires ChatContext; a `TypeError`
  is raised before non-streaming generation if more than one attempt is allowed and the context
  is not a ChatContext). Adds validation failure reasons as new user messages in the conversation,
  allowing iterative improvement through dialogue. Best for complex tasks and agentic workflows.
"""

import abc
import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Generic

import tqdm

from ...core import (
    Backend,
    BaseModelSubclass,
    CBlock,
    Component,
    ComponentParseError,
    ComputedModelOutputThunk,
    Context,
    MelleaLogger,
    ModelOutputThunk,
    PartialValidationResult,
    Requirement,
    S,
    SampleActionType,
    SamplingResult,
    SamplingStrategy,
    ValidationResult,
    log_context,
)
from ...stdlib import functional as mfuncs
from ...telemetry.context import with_context
from ..components import Instruction, Message
from ..context import ChatContext


def finalize_parsed_repr(
    result: ComputedModelOutputThunk, action: Component[S] | CBlock | ModelOutputThunk
) -> list[tuple[Requirement, ValidationResult]]:
    """Set `result.parsed_repr` by parsing it against the caller's `action`.

    Sampling strategies may generate from a different component than the caller's
    action (a repair `Message`, an S2 prompt), and the backend parses the output
    against the component it generated from. Strategies call this so the parsed
    type is always the one the caller's action produces.

    Only a Component knows how to `.parse()` a result. A CBlock has no parse
    semantics, and a ModelOutputThunk does not retain its originating Component —
    only the already-parsed *value* (see ModelOutputThunk.avalue in core/base.py,
    which stores `parsed_repr = value` for CBlock/MOT actions). So there is no
    Component to re-parse against, even for a MOT[Component]; fall back to the raw
    value (mirrors how backends handle non-Component actions).

    If the output cannot be parsed against `action` (e.g. a model answered a
    `@generative` call in prose), `parsed_repr` falls back to the raw value and the
    parse error is returned as a failing validation, so the strategy counts the
    attempt as failed (and can repair it with the error as feedback) instead of
    aborting the whole sampling call or reporting success on a value of the wrong
    type.

    Args:
        result: The computed output to set `parsed_repr` on.
        action: The action the caller asked to sample.

    Returns:
        An empty list if the output parsed (or there is no Component to parse
        against); otherwise one failing `(Requirement, ValidationResult)` pair
        describing the parse error, to add to the attempt's validation results.
    """
    if not isinstance(action, Component):
        result.parsed_repr = result.value  # type: ignore[assignment]
        return []
    try:
        result.parsed_repr = action.parse(result)
    except ComponentParseError as e:
        MelleaLogger.get_logger().warning(
            f"Could not parse the sampled output against {type(action).__name__}; "
            f"keeping the raw value and failing the attempt. {e}"
        )
        result.parsed_repr = result.value  # type: ignore[assignment]
        failure = ValidationResult(False, reason=str(e))
        parse_req = Requirement(
            "The output must be in the expected output format.",
            validation_fn=lambda _ctx: failure,
        )
        return [(parse_req, failure)]
    return []


@dataclass
class _SamplingResultSlice(Generic[S]):
    """Result of a single generate/validate iteration inside a subsample."""

    success: bool
    generation: ComputedModelOutputThunk[S]
    validation: list[tuple[Requirement, ValidationResult]]
    context: Context
    action: SampleActionType


def _get_sampling_result(
    slices: list[_SamplingResultSlice[S]],
    select_from_failure: Callable[
        [
            Sequence[SampleActionType],
            list[ComputedModelOutputThunk],
            list[list[tuple[Requirement, ValidationResult]]],
        ],
        int,
    ],
    exceptions: Sequence[BaseException] | None = None,
) -> SamplingResult[S]:
    """Aggregate per-iteration slices into a SamplingResult.

    Picks the first successful slice as the result; falls back to
    `select_from_failure` over the collected slices when no slice succeeded.
    """
    sample_generations: list[ComputedModelOutputThunk] = []
    sample_validations: list[list[tuple[Requirement, ValidationResult]]] = []
    sample_actions: list[SampleActionType] = []
    sample_contexts: list[Context] = []

    success = False
    best_index = -1

    # Iterate over all entries to accumulate them but only take the first success.
    for i, sample_slice in enumerate(slices):
        if sample_slice.success and not success:
            success = True
            best_index = i

        sample_generations.append(sample_slice.generation)
        sample_validations.append(sample_slice.validation)
        sample_actions.append(sample_slice.action)
        sample_contexts.append(sample_slice.context)

    if not success:
        best_index = select_from_failure(
            sample_actions, sample_generations, sample_validations
        )

    return SamplingResult(
        result_index=best_index,
        success=success,
        sample_generations=sample_generations,
        sample_validations=sample_validations,
        sample_actions=sample_actions,
        sample_contexts=sample_contexts,
        exceptions=exceptions,
    )


class BaseSamplingStrategy(SamplingStrategy):
    """Base class for multiple strategies that reject samples based on given instructions.

    Args:
        loop_budget (int): Maximum number of generate/validate cycles per
            concurrent subsample. Must be greater than 0. Defaults to `1`.
        concurrency_budget (int): Number of concurrent subsamples. Sampling
            generates at most `loop_budget * concurrency_budget` requests
            and stops at the first valid result. Must be greater than 0.
            Defaults to `1` (no concurrency).
            When allowing concurrency, number of generations may substantially increase
            (potentially causing rate-limiting issues depending on the provider)
            and the returned order of results will no longer be deterministic.
        requirements (list[Requirement] | None): Global requirements evaluated
            on every sample, merged with any per-call requirements.

    Examples:
        - `loop_budget=1`: no repair strategies are used.
        - `loop_budget=3, concurrency_budget=1`: generate -> repair -> generate -> repair -> final generate.
        - `loop_budget=2, concurrency_budget=2`: two concurrent subsamples, each with one repair.

    Raises:
        ValueError: If `loop_budget < 1` or `concurrency_budget < 1`.
    """

    loop_budget: int
    concurrency_budget: int

    def __init__(
        self,
        *,
        loop_budget: int = 1,
        concurrency_budget: int = 1,
        requirements: list[Requirement] | None = None,
    ):
        """Initialize BaseSamplingStrategy with budgets and optional global requirements."""
        if loop_budget < 1:
            raise ValueError("Loop budget must be at least 1.")
        if concurrency_budget < 1:
            raise ValueError("Concurrency budget must be at least 1.")

        self.loop_budget = loop_budget
        self.concurrency_budget = concurrency_budget
        self.requirements = requirements

    @staticmethod
    @abc.abstractmethod
    def repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Repair function that is being invoked if not all requirements are fulfilled. It should return a next action component.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: List of actions that have been executed (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_val: List of validation results for the results.

        Returns:
            The next action component and context to be used for the next generation attempt.
        """
        # TODO: For Component/ModelOutputThunk-typing to work, repair strategies should always return a Component with the same parsing
        #       as the initial action used for this sampling strategy.
        ...

    @staticmethod
    @abc.abstractmethod
    def select_from_failure(
        sampled_actions: Sequence[SampleActionType],
        sampled_results: list[ComputedModelOutputThunk],
        sampled_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> int:
        """This function returns the index of the result that should be selected as `.value` iff the loop budget is exhausted and no success.

        Args:
            sampled_actions: List of actions that have been executed (without success).
            sampled_results: List of (unsuccessful) generation results for these actions.
            sampled_val: List of validation results for the results.

        Returns:
            The index of the result that should be selected as `.value`.
        """
        ...

    @staticmethod
    def stream_repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_stream_val: list[list[tuple[Requirement, PartialValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Repair after a mid-stream `"fail"`; the streaming counterpart of `repair`.

        `stream()` calls this when an attempt breaks early on a mid-stream `"fail"`
        (`repair` handles the completed-but-failed case). Override it to retry on
        mid-stream failures under `stream()`.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: Actions executed so far (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_stream_val: Mid-stream `PartialValidationResult` failures per action.

        Returns:
            The next action and context for the next generation attempt.

        Raises:
            NotImplementedError: If the strategy does not override this method.
        """
        raise NotImplementedError(
            "This sampling strategy does not implement stream_repair(); override it "
            "to retry on mid-stream failures when used with stream()."
        )

    async def _sample(
        self,
        action: Component[S] | CBlock | ModelOutputThunk,
        context: Context,
        backend: Backend,
        requirements: list[Requirement],
        *,
        effective_loop_budget: int,
        validation_ctx: Context | None = None,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
        sampling_id: str,
        show_progress: bool = True,
        sample_index: int | None = None,
    ) -> SamplingResult[S]:
        """Execute the rejection-sampling loop.

        Args:
            action: The action object to be sampled. A `Component`, `CBlock`, or `ModelOutputThunk`.
            context: The context to be passed to the sampling strategy.
            backend: The backend used for generating samples.
            requirements: Merged and deduplicated list of requirements.
            effective_loop_budget: The loop budget after hook modification (always >= 1).
            validation_ctx: Optional context to validate over. If None, each sample is validated
                over its own post-generation context.
            format: output format for structured outputs.
            model_options: model options to pass to the backend during generation / validation.
            tool_calls: True if tool calls should be used during this sampling strategy.
            sampling_id: UUID correlating iteration/repair/end hooks for this loop.
            show_progress: if true, a tqdm progress bar is used. Otherwise, messages will still be sent to flog.
            sample_index: Optional 0-based index of this branch within a fan-out strategy (e.g. majority voting). `None` for strategies without an outer fan-out.

        Returns:
            SamplingResult[S]: A result object indicating the success or failure of the sampling process.

        Raises:
            AssertionError: If `select_from_failure` returns an out-of-range index
                into `sample_generations`, or if the selected result's
                `_generate_log` is `None`.
            Exception: If all subsamples raise without producing a result,
                the first non-cancellation exception is re-raised (e.g. a
                backend error).
        """
        flog = MelleaLogger.get_logger()

        with log_context(
            strategy=type(self).__name__, loop_budget=effective_loop_budget
        ):
            # The `logging_redirect_tqdm` approach did not work, so instead we will use the show_progress
            # flag to determine whether we should show the pbar.
            show_progress = (
                show_progress and flog.getEffectiveLevel() <= MelleaLogger.INFO
            )

            total_possible_generations = effective_loop_budget * self.concurrency_budget
            progress_indicator = (
                tqdm.tqdm(
                    iterable=range(total_possible_generations),
                    desc=f"{type(self).__name__}",
                )
                if show_progress
                else None
            )

            # Create `concurrency_budget` concurrent generators that all generate up to the `loop_budget` number of generations.
            generators: list[AsyncGenerator[_SamplingResultSlice[S], Any]] = [
                self._subsample_iteration(
                    subsample_index=idx,
                    iterations=effective_loop_budget,
                    action=action,
                    context=context,
                    backend=backend,
                    requirements=requirements,
                    validation_ctx=validation_ctx,
                    format=format,
                    model_options=model_options,
                    tool_calls=tool_calls,
                    sampling_id=sampling_id,
                    sample_index=sample_index,
                )
                for idx in range(self.concurrency_budget)
            ]

            # Sentinel pushed by each producer when it exhausts its generator.
            # Lets the consumer detect "all producers done" without racing
            # queue.get() against a separate completion future.
            _DONE = object()

            async def _producer(
                generator: AsyncGenerator[_SamplingResultSlice, Any],
                queue: asyncio.Queue[_SamplingResultSlice | object],
            ) -> None:
                """Drain an async generator into a shared queue, then signal completion."""
                try:
                    async for item in generator:
                        await queue.put(item)
                finally:
                    await queue.put(_DONE)

            # Create the queue that the samples are consumed from.
            slice_queue: asyncio.Queue[_SamplingResultSlice | object] = asyncio.Queue()
            producer_tasks = [
                # Use tasks to push to the queue so that we don't need to explicitly await each generator.
                asyncio.create_task(_producer(gen, slice_queue))
                for gen in generators
            ]

            slices: list[_SamplingResultSlice] = []
            producer_results: list[Any] = []

            # Keep track of the producers left. It's the easiest way to ensure we don't deadlock
            # if the producers finish and queue is empty at the same time.
            remaining_producers = len(producer_tasks)
            try:
                while remaining_producers > 0:
                    item = await slice_queue.get()

                    if item is _DONE:
                        remaining_producers -= 1
                        continue

                    assert isinstance(item, _SamplingResultSlice)
                    slices.append(item)

                    if progress_indicator is not None:
                        progress_indicator.update()

                    if item.success:
                        # Found a successful sample. Exit early.
                        break
            finally:
                for t in producer_tasks:
                    t.cancel()  # No-op if already done / cancelled.

                # Wait for cancellations to settle so we don't leak tasks.
                # Capture results so we can surface backend errors that would
                # otherwise be swallowed when no slices made it through.
                producer_results = await asyncio.gather(
                    *producer_tasks, return_exceptions=True
                )

                # Drain anything queued before producers were cancelled.
                while not slice_queue.empty():
                    try:
                        item = slice_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if item is _DONE:
                        continue
                    assert isinstance(item, _SamplingResultSlice)
                    slices.append(item)
                    if progress_indicator is not None:
                        progress_indicator.update()

                if progress_indicator is not None:
                    progress_indicator.close()

            # Collect non-cancellation exceptions raised by subsample producers.
            # Log every exception (default instruct() callers do not inspect
            # SamplingResult), re-raise the first if no attempts completed, and
            # otherwise attach them to SamplingResult.exceptions.
            subsample_exceptions: list[BaseException] = [
                r
                for r in producer_results
                if isinstance(r, BaseException)
                and not isinstance(r, asyncio.CancelledError)
            ]
            for exc in subsample_exceptions:
                flog.warning("A concurrent subsample raised an exception: %s", exc)

            if not slices and subsample_exceptions:
                raise subsample_exceptions[0]

            s_result = _get_sampling_result(
                slices=slices,
                select_from_failure=self.select_from_failure,
                exceptions=subsample_exceptions,
            )

            if s_result.success:
                flog.info("Sampling was successful.")
            else:
                flog.info(
                    f"Invoking select_from_failure after {len(s_result.sample_generations)} failed attempts."
                )

            assert s_result.result_index < len(s_result.sample_generations), (
                "The select_from_failure method did not return a valid result. It must return an index into failed_results."
            )
            assert s_result.result._generate_log is not None
            s_result.result._generate_log.is_final_result = True

            return s_result

    async def _subsample_iteration(
        self,
        subsample_index: int,
        iterations: int,
        action: Component[S] | CBlock | ModelOutputThunk,
        context: Context,
        backend: Backend,
        requirements: list[Requirement],
        *,
        validation_ctx: Context | None = None,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
        sampling_id: str,
        sample_index: int | None = None,
    ) -> AsyncGenerator[_SamplingResultSlice[S], Any]:
        """Run one concurrent subsample: up to `iterations` generate/validate/repair attempts.

        Yields a :class:`_SamplingResultSlice` per attempt and ends early after the first successful slice.
        `subsample_index` (0-based) identifies this subsample within the parent `sample()` call; it is used to derive a
        globally unique iteration counter for telemetry and hooks. `sampling_id` is passed through to the
        iteration and repair hooks this subsample fires. When `validation_ctx` is `None`, each attempt is
        validated over its own post-generation context.
        """
        flog = MelleaLogger.get_logger()
        sampled_results: list[ComputedModelOutputThunk[S]] = []
        sampled_scores: list[list[tuple[Requirement, ValidationResult]]] = []
        sampled_actions: list[SampleActionType] = []

        next_action = deepcopy(action)
        next_context = context
        for i in range(iterations):
            # Globally unique across concurrent subsamples in the parent sample() call.
            current_iteration = subsample_index * iterations + i + 1

            with with_context(sampling_iteration=current_iteration):
                # run a generation pass
                result, result_ctx = await backend.generate_from_context(
                    next_action,
                    ctx=next_context,
                    format=format,
                    model_options=model_options,
                    tool_calls=tool_calls,
                )
                await result.avalue()
                result = ComputedModelOutputThunk(result)

                # Sampling strategies may use different components from the original
                # action. This might cause discrepancies in the expected parsed_repr
                # type / value. Explicitly overwrite that here.
                parse_scores = finalize_parsed_repr(result, action)

                # validation pass; validate over the caller's validation context if they
                # supplied one, otherwise over this attempt's post-generation context.
                val_scores_co = mfuncs.avalidate(
                    reqs=requirements,
                    context=validation_ctx
                    if validation_ctx is not None
                    else result_ctx,
                    backend=backend,
                    output=result,
                    format=None,
                    model_options=model_options,
                    # tool_calls=tool_calls  # Don't support using tool calls in validation strategies.
                )
                val_scores = await val_scores_co

                constraint_scores = list(zip(requirements, val_scores)) + parse_scores
                all_validations_passed = all(bool(s[1]) for s in constraint_scores)
                await self._emit_sampling_iteration(
                    sampling_id=sampling_id,
                    iteration=current_iteration,
                    action=next_action,
                    result=result,
                    validation_results=constraint_scores,
                    backend=backend,
                    sample_index=sample_index,
                )

                if not all_validations_passed:
                    failed = [s for s in constraint_scores if not bool(s[1])]
                    failed_reqs = [
                        r[0].description
                        if r[0].description is not None
                        else "[no description]"
                        for r in failed
                    ]
                    stringify_failed = "\n\t - " + "\n\t - ".join(failed_reqs)
                    flog.info(
                        f"FAILED. Valid: {len(constraint_scores) - len(failed)}/{len(constraint_scores)}. Failed: {stringify_failed}"
                    )

                yield _SamplingResultSlice(
                    success=all_validations_passed,
                    generation=result,
                    validation=constraint_scores,
                    context=result_ctx,
                    action=next_action,
                )

                if all_validations_passed:
                    return

                if i == iterations - 1:
                    # Final iteration: repair output would be discarded, skip it.
                    # The generation budget has been exhausted.
                    return

                # Append failure history before computing the repair so the strategy
                # sees the most recent failed attempt.
                sampled_results.append(result)
                sampled_scores.append(constraint_scores)
                sampled_actions.append(next_action)

                next_action, next_context = self.repair(
                    next_context,
                    result_ctx,
                    sampled_actions,
                    sampled_results,
                    sampled_scores,
                )

                await self._emit_sampling_repair(
                    sampling_id=sampling_id,
                    repair_iteration=current_iteration,
                    failed_action=sampled_actions[-1],
                    failed_result=sampled_results[-1],
                    failed_validations=sampled_scores[-1],
                    repair_action=next_action,
                    repair_context=next_context,
                    backend=backend,
                    sample_index=sample_index,
                )


class RejectionSamplingStrategy(BaseSamplingStrategy):
    """Simple rejection sampling strategy that just repeats the same call on failure."""

    @staticmethod
    def select_from_failure(
        sampled_actions: Sequence[SampleActionType],
        sampled_results: list[ComputedModelOutputThunk],
        sampled_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> int:
        """Always returns the 0th index.

        Args:
            sampled_actions: List of actions that have been executed (without success).
            sampled_results: List of (unsuccessful) generation results for these actions.
            sampled_val: List of validation results for the results.

        Returns:
            The index of the result that should be selected as `.value`.
        """
        return 0

    @staticmethod
    def repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Always returns the unedited, last action.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: List of actions that have been executed (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_val: List of validation results for the results.

        Returns:
            The next action component and context to be used for the next generation attempt.
        """
        return past_actions[-1], old_ctx

    @staticmethod
    def stream_repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_stream_val: list[list[tuple[Requirement, PartialValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Always regenerates the unedited, last action (streaming counterpart of `repair`).

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: Actions executed so far (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_stream_val: Mid-stream `PartialValidationResult` failures per action.

        Returns:
            The next action component and context to be used for the next generation attempt.
        """
        return past_actions[-1], old_ctx


class RepairTemplateStrategy(BaseSamplingStrategy):
    """A sampling strategy that adds a repair string to the instruction object."""

    @staticmethod
    def select_from_failure(
        sampled_actions: Sequence[SampleActionType],
        sampled_results: list[ComputedModelOutputThunk],
        sampled_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> int:
        """Always returns the 0th index.

        Args:
            sampled_actions: List of actions that have been executed (without success).
            sampled_results: List of (unsuccessful) generation results for these actions.
            sampled_val: List of validation results for the results.

        Returns:
            The index of the result that should be selected as `.value`.
        """
        return 0

    @staticmethod
    def repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Adds a description of the requirements that failed to a copy of the original instruction.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: List of actions that have been executed (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_val: List of validation results for the results.

        Returns:
            The next action component and context to be used for the next generation attempt.
        """
        pa = past_actions[-1]
        if isinstance(pa, Instruction):
            # Get failed requirements and their detailed validation reasons
            failed_items = [
                (req, val) for req, val in past_val[-1] if not val.as_bool()
            ]

            # Build repair feedback using ValidationResult.reason when available
            repair_lines = []
            for req, validation in failed_items:
                if validation.reason:
                    repair_lines.append(f"* {validation.reason}")
                else:
                    # Fallback to requirement description if no reason
                    repair_lines.append(f"* {req.description}")

            repair_string = "The following requirements failed before:\n" + "\n".join(
                repair_lines
            )

            return pa.copy_and_repair(repair_string=repair_string), old_ctx
        return pa, old_ctx

    @staticmethod
    def stream_repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_stream_val: list[list[tuple[Requirement, PartialValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Adds the mid-stream failure reasons to a copy of the original instruction.

        Streaming counterpart of `repair`, sourcing reasons from the failing
        chunk's `PartialValidationResult`s.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: Actions executed so far (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_stream_val: Mid-stream `PartialValidationResult` failures per action.

        Returns:
            The next action and context for the next generation attempt.
        """
        pa = past_actions[-1]
        if isinstance(pa, Instruction):
            repair_lines = [
                f"* {pvr.reason}" if pvr.reason else f"* {req.description}"
                for req, pvr in past_stream_val[-1]
            ]
            repair_string = "The following requirements failed before:\n" + "\n".join(
                repair_lines
            )
            return pa.copy_and_repair(repair_string=repair_string), old_ctx
        return pa, old_ctx


def _require_chat_context(context: Context) -> None:
    """Validate the context for multi-turn repair."""
    if not isinstance(context, ChatContext):
        raise TypeError(
            "MultiTurnStrategy needs a ChatContext to repair across turns, "
            f"but got {type(context).__name__}. Use MelleaSession(backend, ChatContext()), "
            "start_session(ctx=ChatContext()), or loop_budget=1."
        )


class MultiTurnStrategy(BaseSamplingStrategy):
    """Rejection sampling with multi-turn conversational repair.

    When the effective loop budget exceeds one, sampling raises `TypeError`
    before the first generation unless the context is a `ChatContext`.
    Streaming checks the context when a failed attempt needs repair.
    Use `MelleaSession(backend, ChatContext())` or `start_session(ctx=ChatContext())`
    for conversation history, or use `loop_budget=1` for a single attempt per branch.
    """

    async def _sample(
        self,
        action: Component[S] | CBlock | ModelOutputThunk,
        context: Context,
        backend: Backend,
        requirements: list[Requirement],
        *,
        effective_loop_budget: int,
        validation_ctx: Context | None = None,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
        sampling_id: str,
        show_progress: bool = True,
        sample_index: int | None = None,
    ) -> SamplingResult[S]:
        """Check the context before starting subsample producers."""
        if effective_loop_budget > 1:
            _require_chat_context(context)
        return await super()._sample(
            action,
            context,
            backend,
            requirements,
            effective_loop_budget=effective_loop_budget,
            validation_ctx=validation_ctx,
            format=format,
            model_options=model_options,
            tool_calls=tool_calls,
            sampling_id=sampling_id,
            show_progress=show_progress,
            sample_index=sample_index,
        )

    @staticmethod
    def select_from_failure(
        sampled_actions: Sequence[SampleActionType],
        sampled_results: list[ComputedModelOutputThunk],
        sampled_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> int:
        """Always returns the last index. The last message from the model will always be returned if all results are failures.

        If utilizing concurrency, this will always be the last turn of one of the multi-turn samples; but there is no guarantee
        of which concurrent sampling it will be from.

        Args:
            sampled_actions: List of actions that have been executed (without success).
            sampled_results: List of (unsuccessful) generation results for these actions.
            sampled_val: List of validation results for the results.

        Returns:
            The index of the result that should be selected as `.value`.
        """
        return -1

    @staticmethod
    def repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_val: list[list[tuple[Requirement, ValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Returns a Message with a description (and validation reasons) of the failed requirements.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: List of actions that have been executed (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_val: List of validation results for the results.

        Returns:
            The next action component and context to be used for the next generation attempt.

        Raises:
            TypeError: If `new_ctx` is not a `ChatContext`.
        """
        _require_chat_context(new_ctx)

        # Get failed requirements and their detailed validation reasons
        failed_items = [(req, val) for req, val in past_val[-1] if not val.as_bool()]

        # Build repair feedback using ValidationResult.reason when available
        repair_lines = []
        for req, validation in failed_items:
            if validation.reason:
                repair_lines.append(f"* {validation.reason}")
            else:
                # Fallback to requirement description if no reason
                repair_lines.append(f"* {req.description}")

        feedback = "\n".join(repair_lines)
        next_action = Message(
            role="user",
            content=(
                f"The following requirements have not been met:\n{feedback}\n"
                f"Please try again to fulfill the requirements."
            ),
        )

        return next_action, new_ctx

    @staticmethod
    def stream_repair(
        old_ctx: Context,
        new_ctx: Context,
        past_actions: Sequence[SampleActionType],
        past_results: Sequence[ComputedModelOutputThunk | None],
        past_stream_val: list[list[tuple[Requirement, PartialValidationResult]]],
    ) -> tuple[SampleActionType, Context]:
        """Returns a Message describing the mid-stream failures.

        Streaming counterpart of `repair`, sourcing reasons from the failing
        chunk's `PartialValidationResult`s.

        Args:
            old_ctx: The context WITHOUT the last action + output.
            new_ctx: The context including the last action + output.
            past_actions: Actions executed so far (without success).
            past_results: Generation results per action, or `None` for an early-broken attempt.
            past_stream_val: Mid-stream `PartialValidationResult` failures per action.

        Returns:
            The next action and context for the next generation attempt.

        Raises:
            TypeError: If `new_ctx` is not a `ChatContext`.
        """
        _require_chat_context(new_ctx)
        repair_lines = [
            f"* {pvr.reason}" if pvr.reason else f"* {req.description}"
            for req, pvr in past_stream_val[-1]
        ]
        feedback = "\n".join(repair_lines)
        next_action = Message(
            role="user",
            content=(
                f"The following requirements have not been met:\n{feedback}\n"
                f"Please try again to fulfill the requirements."
            ),
        )
        return next_action, new_ctx
