# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Low-level primitives for Mellea operations: Instruct, Chat, and friends.

For scripts and applications, prefer `MelleaSession` (via `start_session()`),
which manages context and backend for you. Reach for these functions only when
implementing a custom session or sampling strategy.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, islice
from typing import Any, Literal, TypeVar, cast, overload

from PIL import Image as PILImage

from ..backends import FormatterBackend
from ..core import (
    AudioBlock,
    AudioUrlBlock,
    Backend,
    BaseModelSubclass,
    CBlock,
    Component,
    ComputedModelOutputThunk,
    Context,
    ContextTypeMismatchError,
    GenerateLog,
    ImageBlock,
    ImageUrlBlock,
    MelleaLogger,
    ModelOutputThunk,
    ModelToolCall,
    Requirement,
    S,
    SamplingResult,
    SamplingStrategy,
    Span,
    ValidationResult,
)
from ..helpers import _run_async_in_thread
from ..plugins.hooks.tool import ToolPostInvokePayload, ToolPreInvokePayload
from ..plugins.manager import has_plugins, invoke_hook, is_internal_tool
from ..plugins.types import HookType
from .components import (
    Document,
    Instruction,
    Message,
    MObjectProtocol,
    ToolMessage,
    mify,
)
from .context import SimpleContext
from .sampling import RejectionSamplingStrategy

# Context types whose empty generation view has already been warned about, so the warning
# in `avalidate` fires once per situation rather than on every call. Mirrors the
# `_warned_about` guards the backends keep for the same reason.
_validation_empty_view_warned: set[str] = set()

# Bound to Context so functions can return the same subtype they were given
# (issue #1522): a `ChatContext` in yields a `ChatContext` out, statically.
ContextT = TypeVar("ContextT", bound=Context)


def _enforce_context_type(
    input_ctx: ContextT, output_ctx: Context, *, allow_context_type_change: bool
) -> ContextT:
    """Enforce the input==output context-type convention (issue #1522).

    Mellea functions return the same `Context` subtype they were given. This
    checks that invariant at runtime and returns `output_ctx` narrowed to the
    input type. The runtime type of `output_ctx` is unchanged; only the static
    type is narrowed, which is sound because the types are asserted equal here.

    Args:
        input_ctx (ContextT): The context passed into the function.
        output_ctx (Context): The context the function produced.
        allow_context_type_change (bool): When `True`, a differing output type is
            permitted (the deliberate exception, e.g. switching a session's
            context type) and returned as-is.

    Returns:
        ContextT: `output_ctx`, narrowed to the input context's type.

    Raises:
        ContextTypeMismatchError: If the output context type differs from the
            input context type and `allow_context_type_change` is `False`.
    """
    if type(output_ctx) is type(input_ctx) or allow_context_type_change:
        return cast(ContextT, output_ctx)
    raise ContextTypeMismatchError(type(input_ctx), type(output_ctx))


@overload
def act(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
) -> tuple[ComputedModelOutputThunk[S], ContextT]: ...


@overload
def act(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
) -> tuple[ComputedModelOutputThunk[S], Context]: ...


@overload
def act(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
) -> tuple[ComputedModelOutputThunk[S], Context]: ...


@overload
def act(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[True],
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> SamplingResult[S]: ...


def act(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: bool = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> tuple[ComputedModelOutputThunk[S], ContextT] | SamplingResult[S]:
    """Runs a generic action, and adds both the action and the result to the context.

    Args:
        action: the `Component`, `CBlock`, or `ModelOutputThunk` from which to generate.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        requirements: requirements validated by the sampling strategy. These are only used when a `strategy` is provided; passing them without a `strategy` cannot validate them and raises `ValueError`. (Requirements a component renders into its own prompt — e.g. those attached to an `Instruction` — still shape generation regardless, and are passed via the action, not this parameter.)
        strategy: a SamplingStrategy that describes the strategy for validating and repairing/retrying for the instruct-validate-repair pattern. Defaults to None — no validate/repair loop runs and `requirements` are not validated (see above). Required when `return_sampling_results=True`.
        return_sampling_results: attach the (successful and failed) sampling attempts to the results.
        format: Constrains generation to JSON matching this Pydantic
            schema. The result's `.value` is always a JSON string — not a
            parsed model instance. Parse with
            `MyModel.model_validate_json(str(result))` to get a typed instance.
        model_options: additional model options, which will upsert into the model/backend's defaults.
        tool_calls: if true, tool calling is enabled.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`. Context-type validation scope depends on `return_sampling_results`: with `False`, only the single chosen result context is returned and checked; with `True`, every context in the returned `SamplingResult.sample_contexts` is checked, so a mismatch on any sampling attempt is caught.

    Raises:
        ValueError: if `return_sampling_results=True` without a `strategy`, or if `requirements` are provided without a `strategy` to validate them.
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        A (ComputedModelOutputThunk, Context) with the same context subtype as the input if `return_sampling_results` is `False`, else returns a `SamplingResult`.
        Always returns ComputedModelOutputThunk since sync functions must await completion.
    """
    out = _run_async_in_thread(
        aact(
            action,
            context,
            backend,
            requirements=requirements,
            strategy=strategy,
            return_sampling_results=return_sampling_results,
            format=format,
            model_options=model_options,
            tool_calls=tool_calls,
            silence_context_type_warning=True,  # We can safely silence this here since it's in a sync function.
            allow_context_type_change=allow_context_type_change,
            await_result=True,  # Sync functions must always await
        )  # type: ignore[call-overload, misc]
    )

    computed = False
    if isinstance(out, SamplingResult):
        computed = out.result.is_computed()
    else:
        mot, _ = out
        computed = mot.is_computed()
    assert computed, "Synchronous functions must return a computed result."

    return out


@overload
def instruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
) -> tuple[ComputedModelOutputThunk[str], ContextT]: ...


@overload
def instruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
) -> tuple[ComputedModelOutputThunk[str], Context]: ...


@overload
def instruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
) -> tuple[ComputedModelOutputThunk[str], Context]: ...


@overload
def instruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[True],
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> SamplingResult[str]: ...


def instruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: bool = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> tuple[ComputedModelOutputThunk[str], ContextT] | SamplingResult[str]:
    """Generates from an instruction.

    Args:
        description: The description of the instruction.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        requirements: A list of requirements that the instruction can be validated against.
        icl_examples: A list of in-context-learning examples that the instruction can be validated against.
        grounding_context: A list of grounding contexts that the instruction can use. They can bind as variables using a (key: str, value: str | ContentBlock) tuple.
        user_variables: Jinja2 substitutions applied to the `description`, `prefix`, requirement strings, and `icl_examples`. Those fields must be strings (`requirements` may also be `Requirement` instances). Grounding documents are passed through as-is and are not templated.
        prefix: A prefix string or ContentBlock to use when generating the instruction.
        output_prefix: A string or ContentBlock that defines a prefix for the output generation. Usually you do not need this.
        strategy: A SamplingStrategy that describes the strategy for validating and repairing/retrying for the instruct-validate-repair pattern. None means that no particular sampling strategy is used.
        return_sampling_results: attach the (successful and failed) sampling attempts to the results.
        format: Constrains generation to JSON matching this Pydantic
            schema. The result's `.value` is always a JSON string — not a
            parsed model instance. Parse with
            `MyModel.model_validate_json(str(result))` to get a typed instance.
        model_options: Additional model options, which will upsert into the model/backend's defaults.
        tool_calls: If true, tool calling is enabled.
        images: A list of images to be used in the instruction or None if none.
        audio: A list of audio blocks to be used in the instruction or None if none.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        A (ComputedModelOutputThunk, Context) with the same context subtype as the input if `return_sampling_results` is `False`, else returns a `SamplingResult`.
        Always returns ComputedModelOutputThunk since sync functions must await completion.
    """
    requirements = [] if requirements is None else requirements
    icl_examples = [] if icl_examples is None else icl_examples
    grounding_context = dict() if grounding_context is None else grounding_context

    images = _parse_and_clean_image_args(images)

    # All instruction options are forwarded to create a new Instruction object.
    i = Instruction(
        description=description,
        requirements=requirements,
        icl_examples=icl_examples,
        grounding_context=grounding_context,
        user_variables=user_variables,
        prefix=prefix,
        output_prefix=output_prefix,
        images=images,
        audio=audio,
    )

    # The Instruction renders its own requirements into the prompt regardless of
    # strategy, so only forward them to act when a strategy will validate them.
    # Passing them without a strategy would raise (see aact).
    return act(
        i,
        context=context,
        backend=backend,
        requirements=i.requirements if strategy is not None else None,
        strategy=strategy,
        return_sampling_results=return_sampling_results,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        allow_context_type_change=allow_context_type_change,
    )  # type: ignore[call-overload]


@overload
def chat(
    content: str,
    context: ContextT,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
) -> tuple[Message, ContextT]: ...


@overload
def chat(
    content: str,
    context: Context,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
) -> tuple[Message, Context]: ...


@overload
def chat(
    content: str,
    context: Context,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
) -> tuple[Message, Context]: ...


def chat(
    content: str,
    context: ContextT,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> tuple[Message, Context]:
    """Sends a simple chat message and returns the response. Adds both messages to the Context.

    Args:
        content: The message text to send.
        context: The current conversation context.
        backend: The backend used to generate the response.
        role: The role for the outgoing message (default `"user"`).
        images: Optional list of images to include in the message.
        audio: Optional list of audio blocks to include in the message.
        documents: Optional documents to attach to the message. Each element
            may be a string or a `Document` object.
        user_variables: Optional Jinja variable substitutions applied to `content`.
        format: Optional Pydantic model for constrained decoding of the response.
        model_options: Additional model options to merge with backend defaults.
        tool_calls: If true, tool calling is enabled.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        Tuple of the assistant `Message` and the updated `Context` (same subtype as the input).
    """
    if user_variables is not None:
        content_resolved = Instruction.apply_user_dict_from_jinja(
            user_variables, content
        )
    else:
        content_resolved = content
    images = _parse_and_clean_image_args(images)
    user_message = Message(
        role=role,
        content=content_resolved,
        images=images,
        audio=audio,
        documents=documents,
    )

    result, new_ctx = act(
        user_message,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        allow_context_type_change=allow_context_type_change,  # type: ignore[call-overload]
    )
    parsed_assistant_message = result.parsed_repr
    assert isinstance(parsed_assistant_message, Message)

    return parsed_assistant_message, new_ctx


def validate(
    reqs: Requirement | list[Requirement],
    context: Context,
    backend: Backend,
    *,
    output: ModelOutputThunk | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    generate_logs: list[GenerateLog]
    | None = None,  # TODO: Can we get rid of gen logs here and in act?
    input: CBlock | ModelOutputThunk | None = None,
) -> list[ValidationResult]:
    """Validates a set of requirements over the given context.

    Validation always runs over `context`, in the caller's own context type. `output`
    designates *which* output is under judgement; see `avalidate` for details.

    Args:
        reqs: A single `Requirement` or a list of them to validate.
        context: The context to validate over.
        backend: The backend used for LLM-as-a-judge requirements.
        output: Optional model output designating the validation target. When `None`, the
            context's last output is validated.
        format: Optional Pydantic model for constrained decoding.
        model_options: Additional model options to merge with backend defaults.
        generate_logs: Optional list to append generation logs to.
        input: Optional input to append to the validation context, for judging an output
            against a specific input rather than the whole conversation. It is added
            ahead of `output` if `output` is provided. See `avalidate` for the visibility
            caveat on contexts that render no history.

    Returns:
        List of `ValidationResult` objects, one per requirement.
    """
    # Run everything in the specific event loop for this session.

    out = _run_async_in_thread(
        avalidate(
            reqs=reqs,
            context=context,
            backend=backend,
            output=output,
            format=format,
            model_options=model_options,
            generate_logs=generate_logs,
            input=input,
        )
    )

    # Wait for and return the result.
    return out


@overload
def query(
    obj: Any,
    query: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
) -> tuple[ComputedModelOutputThunk, ContextT]: ...


@overload
def query(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
) -> tuple[ComputedModelOutputThunk, Context]: ...


@overload
def query(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
) -> tuple[ComputedModelOutputThunk, Context]: ...


def query(
    obj: Any,
    query: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> tuple[ComputedModelOutputThunk, Context]:
    """Query method for retrieving information from an object.

    Args:
        obj : The object to be queried. It should be an instance of MObject or can be converted to one if necessary.
        query:  The string representing the query to be executed against the object.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        format:  format for output parsing.
        model_options: Model options to pass to the backend.
        tool_calls: If true, the model may make tool calls. Defaults to False.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        tuple[ComputedModelOutputThunk, Context]: The result of the query and updated context (same subtype as the input).
    """
    if not isinstance(obj, MObjectProtocol):
        obj = mify(obj)

    assert isinstance(obj, MObjectProtocol)
    q = obj.get_query_object(query)

    answer = act(
        q,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        allow_context_type_change=allow_context_type_change,  # type: ignore[call-overload]
    )
    return answer


@overload
def transform(
    obj: Any,
    transformation: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: Literal[False] = False,
) -> tuple[ModelOutputThunk | Any, ContextT]: ...


@overload
def transform(
    obj: Any,
    transformation: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: Literal[True],
) -> tuple[ModelOutputThunk | Any, Context]: ...


@overload
def transform(
    obj: Any,
    transformation: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: bool,
) -> tuple[ModelOutputThunk | Any, Context]: ...


def transform(
    obj: Any,
    transformation: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: bool = False,
) -> tuple[ModelOutputThunk | Any, Context]:
    """Transform method for creating a new object with the transformation applied.

    Args:
        obj: The object to be queried. It should be an instance of MObject or can be converted to one if necessary.
        transformation:  The string representing the query to be executed against the object.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        format: format for output parsing; usually not needed with transform.
        model_options: Model options to pass to the backend.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        (ModelOutputThunk | Any, Context): The result of the transformation as processed by the backend, with the same context subtype as the input. If no tools were called,
        the return type will be always be (ModelOutputThunk, Context). If a tool was called, the return type will be the return type
        of the function called, usually the type of the object passed in.
    """
    if not isinstance(obj, MObjectProtocol):
        obj = mify(obj)

    assert isinstance(obj, MObjectProtocol)
    t = obj.get_transform_object(transformation)

    # Check that your model / backend supports tool calling.
    # This might throw an error when tools are provided but can't be handled by one or the other.
    transformed, new_ctx = act(
        t,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=True,
        allow_context_type_change=allow_context_type_change,  # type: ignore[call-overload]
    )

    tools = call_tools(transformed, backend)

    # Transform only supports calling one tool call since it cannot currently synthesize multiple outputs.
    # Attempt to choose the best one to call.
    chosen_tool: ToolMessage | None = None
    if len(tools) == 1:
        # Only one function was called. Choose that one.
        chosen_tool = tools[0]

    elif len(tools) > 1:
        for output in tools:
            if type(output._tool_output) is type(obj):
                chosen_tool = output
                break

        if chosen_tool is None:
            chosen_tool = tools[0]

        MelleaLogger.get_logger().warning(
            f"multiple tool calls returned in transform of {obj} with description '{transformation}'; picked `{chosen_tool.name}`"
            # type: ignore
        )

    if chosen_tool:
        # Tell the user the function they should've called if no generated values were added.
        if len(chosen_tool._tool.args.keys()) == 0:
            MelleaLogger.get_logger().warning(
                f"the transform of {obj} with transformation description '{transformation}' resulted in a tool call with no generated arguments; consider calling the function `{chosen_tool._tool.name}` directly"
            )

        new_ctx = new_ctx.add(chosen_tool)
        MelleaLogger.get_logger().info(
            "added a tool message from transform to the context"
        )
        return chosen_tool._tool_output, new_ctx

    return transformed, new_ctx


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[S], ContextT]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[S], Context]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: bool = False,
) -> tuple[ComputedModelOutputThunk[S], ContextT]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[True],
    await_result: bool = False,
) -> tuple[ComputedModelOutputThunk[S], Context]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[S], ContextT]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[S], Context]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[S], Context]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: Context,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[S], Context]: ...


@overload
async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[True],
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: bool = False,
    await_result: bool = False,
) -> SamplingResult[S]: ...


async def aact(
    action: Component[S] | CBlock | ModelOutputThunk,
    context: ContextT,
    backend: Backend,
    *,
    requirements: list[Requirement] | None = None,
    strategy: SamplingStrategy | None = None,
    return_sampling_results: bool = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    silence_context_type_warning: bool = False,
    allow_context_type_change: bool = False,
    await_result: bool = False,
) -> tuple[ModelOutputThunk[S], ContextT] | SamplingResult:
    """Asynchronous version of .act; runs a generic action, and adds both the action and the result to the context.

    Args:
        action: the `Component`, `CBlock`, or `ModelOutputThunk` from which to generate.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        requirements: requirements validated by the sampling strategy. These are only used when a `strategy` is provided; passing them without a `strategy` cannot validate them and raises `ValueError`. (Requirements a component renders into its own prompt — e.g. those attached to an `Instruction` — still shape generation regardless, and are passed via the action, not this parameter.)
        strategy: a SamplingStrategy that describes the strategy for validating and repairing/retrying for the instruct-validate-repair pattern. Defaults to None — in that case no validate/repair loop runs, `requirements` are not validated (see above), and, unless `await_result=True`, the returned thunk is uncomputed. Required when `return_sampling_results=True`.
        return_sampling_results: attach the (successful and failed) sampling attempts to the results.
        format: Constrains generation to JSON matching this Pydantic
            schema. The result's `.value` is always a JSON string — not a
            parsed model instance. Parse with
            `MyModel.model_validate_json(str(result))` to get a typed instance.
        model_options: additional model options, which will upsert into the model/backend's defaults.
        tool_calls: if true, tool calling is enabled.
        silence_context_type_warning: if called directly from an asynchronous function, will log a warning if not using a SimpleContext
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError` to enforce the input==output context-type convention. Context-type validation scope depends on `return_sampling_results`: with `False`, only the single chosen result context is returned and checked; with `True`, every context in the returned `SamplingResult.sample_contexts` is checked, so a mismatch on any sampling attempt is caught.
        await_result: if False and strategy is None, returns uncomputed ModelOutputThunk for streaming. If True or strategy is not None, awaits and returns ComputedModelOutputThunk. Default is False.

    Raises:
        ValueError: if `return_sampling_results=True` without a `strategy`, or if `requirements` are provided without a `strategy` to validate them.
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.

    Returns:
        A (ModelOutputThunk, Context) with the same context subtype as the input if `return_sampling_results` is `False`, else returns a `SamplingResult`.
    """
    import time
    import traceback

    action_id = str(uuid.uuid4())

    if not silence_context_type_warning and not isinstance(context, SimpleContext):
        MelleaLogger.get_logger().warning(
            "Not using a SimpleContext with asynchronous requests could cause unexpected results due to stale contexts. Ensure you await between requests."
            "\nSee the async section of the docs: https://docs.mellea.ai/how-to/use-async-and-streaming"
        )

    _component_type_name = type(action).__name__

    # --- component_pre_execute hook ---
    if has_plugins(HookType.COMPONENT_PRE_EXECUTE):
        from ..plugins.hooks.component import ComponentPreExecutePayload

        pre_exec_payload = ComponentPreExecutePayload(
            action_id=action_id,
            component_type=_component_type_name,
            action=action,
            context_view=context.view_for_generation(),
            requirements=requirements or [],
            model_options=model_options or {},
            format=format,
            strategy=strategy,
            tool_calls_enabled=tool_calls,
        )
        _, pre_exec_payload = await invoke_hook(
            HookType.COMPONENT_PRE_EXECUTE, pre_exec_payload, backend=backend
        )
        strategy = pre_exec_payload.strategy or strategy
        requirements = pre_exec_payload.requirements or requirements
        model_options = pre_exec_payload.model_options or model_options
        format = pre_exec_payload.format
        tool_calls = pre_exec_payload.tool_calls_enabled

    t0 = time.monotonic()

    try:
        sampling_result: SamplingResult | None = None
        generate_logs: list[GenerateLog] = []

        if return_sampling_results and strategy is None:
            raise ValueError(
                "Must provide a SamplingStrategy when return_sampling_results==True."
            )

        if strategy is None:
            # No strategy means no validate/repair loop, so requirements passed
            # here cannot be validated and would be silently dropped. Raise instead.
            # (Requirements a component renders into its own prompt — e.g. an
            # `Instruction`'s — shape generation regardless; callers such as
            # `instruct` simply don't forward those here when no strategy is set.)
            if requirements:
                raise ValueError(
                    "Requirements were provided without a SamplingStrategy, so they "
                    "cannot be validated: "
                    f"{[getattr(r, 'description', str(r)) for r in requirements]}. "
                    "Pass a `strategy` (e.g. RejectionSamplingStrategy) to validate "
                    "them."
                )

            result, new_ctx = await backend.generate_from_context(
                action,
                ctx=context,
                format=format,
                model_options=model_options,
                tool_calls=tool_calls,
            )
            # Only await and wrap if await_result is True
            if await_result:
                await result.avalue()

                # ._generate_log should never be None after generation.
                assert result._generate_log is not None
                result._generate_log.is_final_result = True
                generate_logs.append(result._generate_log)

                # Wrap in ComputedModelOutputThunk to indicate it's fully computed
                computed_result = ComputedModelOutputThunk(result)
                result = computed_result  # type: ignore

        else:
            # Always sample if a strategy is provided, even if no requirements were provided.
            # Some sampling strategies don't use requirements or set them when instantiated.

            sampling_result = await strategy.sample(
                action,
                context=context,
                backend=backend,
                requirements=requirements,
                validation_ctx=None,
                format=format,
                model_options=model_options,
                tool_calls=tool_calls,
            )

            assert sampling_result.sample_generations is not None
            for gen_result in sampling_result.sample_generations:
                assert (
                    gen_result._generate_log is not None
                )  # Cannot be None after generation.
                generate_logs.append(gen_result._generate_log)

            new_ctx = sampling_result.result_ctx
            result = sampling_result.result
            assert sampling_result.result._generate_log is not None
            assert sampling_result.result._generate_log.is_final_result, (
                "generate logs from the final result returned by the sampling strategy must be marked as final"
            )

        # Enforce the input==output context-type convention (issue #1522)
        # BEFORE the success hook fires. A rejected context must emit only the
        # error path: if this ran after `component_post_success`, a mismatch
        # would fire both success and error terminal hooks for one call (the
        # tracing plugin would close the action span as successful, then the
        # `except` below would fire `component_post_error`). Validating here
        # keeps a rejected call on the error path alone.
        if return_sampling_results:
            assert (
                sampling_result is not None
            )  # Needed for the type checker but should never happen.
            # `SamplingResult` does not statically track its context type, so the
            # convention can only be enforced at runtime here. Check every sample
            # context, not just the chosen one, so a strategy that produces a
            # mismatched context for any attempt is caught rather than silently
            # returned.
            for sample_ctx in sampling_result.sample_contexts:
                _enforce_context_type(
                    context,
                    sample_ctx,
                    allow_context_type_change=allow_context_type_change,
                )
        else:
            new_ctx = _enforce_context_type(
                context, new_ctx, allow_context_type_change=allow_context_type_change
            )

        # --- component_post_success hook ---
        if has_plugins(HookType.COMPONENT_POST_SUCCESS):
            from ..plugins.hooks.component import ComponentPostSuccessPayload

            success_payload = ComponentPostSuccessPayload(
                action_id=action_id,
                component_type=_component_type_name,
                action=action,
                result=result,
                context_before=context,
                context_after=new_ctx,
                generate_log=generate_logs[-1] if generate_logs else None,
                sampling_results=sampling_result.sample_generations
                if sampling_result
                else None,
                sampling_success=sampling_result.success if sampling_result else None,
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            await invoke_hook(
                HookType.COMPONENT_POST_SUCCESS, success_payload, backend=backend
            )

        if return_sampling_results:
            # Guaranteed non-None: `return_sampling_results=True` requires a
            # strategy (validated above), and the strategy branch assigns it.
            assert sampling_result is not None
            return sampling_result
        else:
            # `new_ctx` was validated and narrowed to `ContextT` by
            # `_enforce_context_type` in the `else` branch above; mypy widens it
            # back to `Context` at the branch join, so re-narrow for the return.
            return result, cast(ContextT, new_ctx)

    except BaseException as exc:
        # --- component_post_error hook ---
        if has_plugins(HookType.COMPONENT_POST_ERROR):
            from ..plugins.hooks.component import ComponentPostErrorPayload

            error_payload = ComponentPostErrorPayload(
                action_id=action_id,
                component_type=_component_type_name,
                action=action,
                error=exc,
                error_type=type(exc).__name__,
                stack_trace=traceback.format_exc(),
                context=context,
                model_options=model_options or {},
            )
            await invoke_hook(
                HookType.COMPONENT_POST_ERROR, error_payload, backend=backend
            )
        raise


@overload
async def ainstruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[str], ContextT]: ...


@overload
async def ainstruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[str], Context]: ...


@overload
async def ainstruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: bool = False,
) -> tuple[ComputedModelOutputThunk[str], ContextT]: ...


@overload
async def ainstruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
    await_result: bool = False,
) -> tuple[ComputedModelOutputThunk[str], Context]: ...


@overload
async def ainstruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[str], ContextT]: ...


@overload
async def ainstruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[str], Context]: ...


@overload
async def ainstruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk[str], Context]: ...


@overload
async def ainstruct(
    description: str,
    context: Context,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: None = None,
    return_sampling_results: Literal[False] = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk[str], Context]: ...


@overload
async def ainstruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: Literal[True],
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
    await_result: bool = False,
) -> SamplingResult[str]: ...


async def ainstruct(
    description: str,
    context: ContextT,
    backend: Backend,
    *,
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    requirements: list[Requirement | str] | None = None,
    icl_examples: list[str | CBlock] | None = None,
    grounding_context: dict[str, str | Span] | None = None,
    user_variables: dict[str, str] | None = None,
    prefix: str | CBlock | None = None,
    output_prefix: str | CBlock | None = None,
    strategy: SamplingStrategy | None = RejectionSamplingStrategy(loop_budget=2),
    return_sampling_results: bool = False,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
    await_result: bool = False,
) -> tuple[ModelOutputThunk[str], ContextT] | SamplingResult:
    """Generates from an instruction.

    Args:
        description: The description of the instruction.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        requirements: A list of requirements that the instruction can be validated against.
        icl_examples: A list of in-context-learning examples that the instruction can be validated against.
        grounding_context: A list of grounding contexts that the instruction can use. They can bind as variables using a (key: str, value: str | ContentBlock) tuple.
        user_variables: Jinja2 substitutions applied to the `description`, `prefix`, requirement strings, and `icl_examples`. Those fields must be strings (`requirements` may also be `Requirement` instances). Grounding documents are passed through as-is and are not templated.
        prefix: A prefix string or ContentBlock to use when generating the instruction.
        output_prefix: A string or ContentBlock that defines a prefix for the output generation. Usually you do not need this.
        strategy: A SamplingStrategy that describes the strategy for validating and repairing/retrying for the instruct-validate-repair pattern. None means that no particular sampling strategy is used.
        return_sampling_results: attach the (successful and failed) sampling attempts to the results.
        format: Constrains generation to JSON matching this Pydantic
            schema. The result's `.value` is always a JSON string — not a
            parsed model instance. Parse with
            `MyModel.model_validate_json(str(result))` to get a typed instance.
        model_options: Additional model options, which will upsert into the model/backend's defaults.
        tool_calls: If true, tool calling is enabled.
        images: A list of images to be used in the instruction or None if none.
        audio: A list of audio blocks to be used in the instruction or None if none.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.
        await_result: if False and strategy is None, returns uncomputed ModelOutputThunk for streaming. If True or strategy is not None, awaits and returns ComputedModelOutputThunk. Default is False.

    Returns:
        A (ModelOutputThunk, Context) if `return_sampling_results` is `False`, else returns a `SamplingResult`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.
    """
    requirements = [] if requirements is None else requirements
    icl_examples = [] if icl_examples is None else icl_examples
    grounding_context = dict() if grounding_context is None else grounding_context

    images = _parse_and_clean_image_args(images)

    # All instruction options are forwarded to create a new Instruction object.
    i = Instruction(
        description=description,
        requirements=requirements,
        icl_examples=icl_examples,
        grounding_context=grounding_context,
        user_variables=user_variables,
        prefix=prefix,
        output_prefix=output_prefix,
        images=images,
        audio=audio,
    )

    # The Instruction renders its own requirements into the prompt regardless of
    # strategy, so only forward them to aact when a strategy will validate them.
    # Passing them without a strategy would raise (see aact).
    return await aact(
        i,
        context=context,
        backend=backend,
        requirements=i.requirements if strategy is not None else None,
        strategy=strategy,
        return_sampling_results=return_sampling_results,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        allow_context_type_change=allow_context_type_change,
        await_result=await_result,
    )  # type: ignore[call-overload]


@overload
async def achat(
    content: str,
    context: ContextT,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
) -> tuple[Message, ContextT]: ...


@overload
async def achat(
    content: str,
    context: Context,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
) -> tuple[Message, Context]: ...


@overload
async def achat(
    content: str,
    context: Context,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
) -> tuple[Message, Context]: ...


async def achat(
    content: str,
    context: ContextT,
    backend: Backend,
    *,
    role: Message.Role = "user",
    images: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
    audio: list[AudioBlock | AudioUrlBlock] | None = None,
    documents: Iterable[str | Document] | None = None,
    user_variables: dict[str, str] | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
) -> tuple[Message, Context]:
    """Sends a simple chat message and returns the response. Adds both messages to the Context.

    Args:
        content: The message text to send.
        context: The current conversation context.
        backend: The backend used to generate the response.
        role: The role for the outgoing message (default `"user"`).
        images: Optional list of images to include in the message.
        audio: Optional list of audio blocks to include in the message.
        documents: Optional documents to attach to the message. Each element
            may be a string or a `Document` object.
        user_variables: Optional Jinja variable substitutions applied to `content`.
        format: Optional Pydantic model for constrained decoding of the response.
        model_options: Additional model options to merge with backend defaults.
        tool_calls: If true, tool calling is enabled.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Returns:
        Tuple of the assistant `Message` and the updated `Context`.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.
    """
    if user_variables is not None:
        content_resolved = Instruction.apply_user_dict_from_jinja(
            user_variables, content
        )
    else:
        content_resolved = content
    images = _parse_and_clean_image_args(images)
    user_message = Message(
        role=role,
        content=content_resolved,
        images=images,
        audio=audio,
        documents=documents,
    )

    result, new_ctx = await aact(
        user_message,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        # `allow_context_type_change` is a runtime bool here, so it matches
        # neither the `Literal[True]` nor the `Literal[False]` overload; the
        # impl signature (which accepts `bool`) handles it correctly.
        allow_context_type_change=allow_context_type_change,  # type: ignore[call-overload]
        await_result=True,  # Must compute for Message parsing below.
    )
    parsed_assistant_message = result.parsed_repr
    assert isinstance(parsed_assistant_message, Message)

    return parsed_assistant_message, new_ctx


async def avalidate(
    reqs: Requirement | list[Requirement],
    context: Context,
    backend: Backend,
    *,
    output: ModelOutputThunk | None = None,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    generate_logs: list[GenerateLog] | None = None,
    input: CBlock | ModelOutputThunk | None = None,
) -> list[ValidationResult]:
    """Asynchronous version of .validate; validates a set of requirements over the given context.

    Validation always runs over `context`, in the caller's own context type, so requirements
    (including adapter-backed ones) see the same conversation the model saw. `output`
    designates *which* output is under judgement: it is appended to `context` unless it is
    already the context's last entry, and the requirement then validates that output. An
    `output` that appears earlier in `context` is appended too, so validating an output from
    a previous turn works and the judge still sees the conversation around it.

    Args:
        reqs: A single `Requirement` or a list of them to validate.
        context: The context to validate over.
        backend: The backend used for LLM-as-a-judge requirements.
        output: Optional model output designating the validation target. When `None`, the
            context's last output is validated.
        format: Optional Pydantic model for constrained decoding.
        model_options: Additional model options to merge with backend defaults.
        generate_logs: Optional list to append generation logs to.
        input: Optional input to append to the validation context, for judging an output
            against a specific input rather than the whole conversation. It is added ahead
            of `output`  if `output` is provided, so the judge sees the pair in order. It only reaches
            the model if the context renders history: on a context whose `view_for_generation()`
            is empty (`SimpleContext`), nothing added here is visible to the judge.

    Returns:
        List of `ValidationResult` objects, one per requirement.
    """
    # Turn a solitary requirement in to a list of requirements, and then reqify if needed.
    reqs = [reqs] if not isinstance(reqs, list) else reqs
    reqs = [Requirement(req) if type(req) is str else req for req in reqs]

    validation_id = str(uuid.uuid4())

    validation_target_ctx = context

    if input is not None:
        validation_target_ctx = validation_target_ctx.add(input)

    # `output` designates the validation target rather than replacing the context, and
    # `Requirement.validate` re-derives that target from `ctx.last_output()` -- so `output`
    # has to end up last. It is added unless it is already the final entry, which is the
    # sampling path: ComputedModelOutputThunk reassigns __class__ in place, so the thunk
    # passed here *is* the one already at the tail, and re-adding it would only render the
    # judged output twice. Anything else is added, including an `output` that appears
    # earlier in the chain (validating an older output); `Context.as_list` tolerates a
    # repeated span because its cycle guard tracks nodes rather than data.
    if output is not None and validation_target_ctx.node_data is not output:
        validation_target_ctx = validation_target_ctx.add(output)

    # A context that renders no history hands the judge nothing but the requirement and the
    # inlined output, and `input` is the only thing that costs. A plain LLM-as-a-judge
    # requirement loses nothing (its template inlines the output either way), and an
    # adapter-backed requirement is already reported by the backend, which knows whether the
    # adapter was actually reached: openai/huggingface raise or fall back with a warning,
    # and the other backends reject aLoRA outright. Warning here too would duplicate that,
    # and would misfire in the case where the named adapter is absent -- the backend then
    # never takes the adapter path at all and LLM-as-a-judge handles it correctly.
    view = validation_target_ctx.view_for_generation()
    if input is not None and not view and validation_target_ctx.as_list():
        ctx_type = type(validation_target_ctx).__name__
        # `view_for_generation()` returning None means the history is non-linear and
        # cannot be rendered at all; [] means it renders, but to nothing.
        detail = (
            f"view_for_generation() is None: {ctx_type} has a non-linear history, so no"
            " conversation can be rendered"
            if view is None
            else f"view_for_generation() is empty: {ctx_type} renders no conversation"
        )
        # Deduped the way the backends' `_warned_about` guards are: without this, the
        # warning fires on every single `avalidate` call.
        warn_key = f"{ctx_type}:{view is None}"
        if warn_key not in _validation_empty_view_warned:
            _validation_empty_view_warned.add(warn_key)
            MelleaLogger.get_logger().warning(
                f"validating over a context whose {detail}, so `input` never reaches the"
                " judge. Pass a context that renders history (e.g. ChatContext) to"
                " validate against the input."
            )

    # --- validation_pre_check hook ---
    if has_plugins(HookType.VALIDATION_PRE_CHECK):
        from ..plugins.hooks.validation import ValidationPreCheckPayload

        pre_payload = ValidationPreCheckPayload(
            validation_id=validation_id,
            requirements=reqs,
            target=output,
            context=validation_target_ctx,
            model_options=model_options or {},
        )
        _, pre_payload = await invoke_hook(
            HookType.VALIDATION_PRE_CHECK, pre_payload, backend=backend
        )
        reqs = pre_payload.requirements
        model_options = pre_payload.model_options or model_options

    # Compute the spans the requirements will read *before* fanning out. Every requirement
    # binds the same validation target, `Requirement.parts()` exposes it, and each backend
    # awaits the uncomputed leaves of its action -- so with two or more requirements the
    # gather below would have two tasks calling `avalue()` on one uncomputed thunk at once.
    # That deadlocks: `ModelOutputThunk.astream()` supports a single consumer, so one task
    # takes the completion signal and the other waits forever for a chunk that never comes.
    # Awaiting here, sequentially, means the fan-out only ever sees computed thunks.
    if isinstance(input, ModelOutputThunk) and not input.is_computed():
        await input.avalue()

    validation_target = validation_target_ctx.last_output()
    if validation_target is not None and not validation_target.is_computed():
        await validation_target.avalue()

    rvs: list[ValidationResult] = []
    coroutines: list[Coroutine[Any, Any, ValidationResult]] = []

    for requirement in reqs:
        val_result_co = requirement.validate(
            backend, validation_target_ctx, format=format, model_options=model_options
        )
        coroutines.append(val_result_co)

    exception: BaseException | None = None
    try:
        for val_result in await asyncio.gather(*coroutines):
            rvs.append(val_result)

            # If the validator utilized a backend to generate a result, attach the corresponding
            # info to the generate_logs list.
            if generate_logs is not None:
                if val_result.thunk is not None:
                    thunk = val_result.thunk
                    assert (
                        thunk._generate_log is not None
                    )  # Cannot be None after generation.
                    generate_logs.append(thunk._generate_log)
                else:
                    # We have to append None here so that the logs line-up.
                    # TODO: A better solution should be found for this edge case.
                    #       This is the only scenario where ValidationResults are supposed to line
                    #       up with GenerateLogs.
                    generate_logs.append(None)  # type: ignore
    except BaseException as exc:
        exception = exc
        raise
    finally:
        # --- validation_post_check hook ---
        if has_plugins(HookType.VALIDATION_POST_CHECK):
            from ..plugins.hooks.validation import ValidationPostCheckPayload

            post_payload = ValidationPostCheckPayload(
                validation_id=validation_id,
                requirements=reqs,
                results=rvs,
                all_validations_passed=exception is None and all(bool(r) for r in rvs),
                passed_count=sum(1 for r in rvs if bool(r)),
                failed_count=sum(1 for r in rvs if not bool(r)),
                exception=exception,
            )
            _, post_payload = await invoke_hook(
                HookType.VALIDATION_POST_CHECK, post_payload, backend=backend
            )
            rvs = post_payload.results

    return rvs


@overload
async def aquery(
    obj: Any,
    query: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk, ContextT]: ...


@overload
async def aquery(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk, Context]: ...


@overload
async def aquery(
    obj: Any,
    query: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[False] = False,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk, ContextT]: ...


@overload
async def aquery(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: Literal[True],
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk, Context]: ...


@overload
async def aquery(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[True],
) -> tuple[ComputedModelOutputThunk, Context]: ...


@overload
async def aquery(
    obj: Any,
    query: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool,
    await_result: Literal[False] = False,
) -> tuple[ModelOutputThunk, Context]: ...


async def aquery(
    obj: Any,
    query: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    tool_calls: bool = False,
    allow_context_type_change: bool = False,
    await_result: bool = False,
) -> tuple[ModelOutputThunk, Context]:
    """Query method for retrieving information from an object.

    Args:
        obj : The object to be queried. It should be an instance of MObject or can be converted to one if necessary.
        query:  The string representing the query to be executed against the object.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        format:  format for output parsing.
        model_options: Model options to pass to the backend.
        tool_calls: If true, the model may make tool calls. Defaults to False.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.
        await_result: if False (default), returns uncomputed ModelOutputThunk. If True, awaits and returns ComputedModelOutputThunk.

    Returns:
        tuple[ModelOutputThunk, Context]: The result of the query and updated context.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.
    """
    if not isinstance(obj, MObjectProtocol):
        obj = mify(obj)

    assert isinstance(obj, MObjectProtocol)
    q = obj.get_query_object(query)

    answer = await aact(
        q,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=tool_calls,
        allow_context_type_change=allow_context_type_change,
        await_result=await_result,  # type: ignore[call-overload]
    )
    return answer


@overload
async def atransform(
    obj: Any,
    transformation: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: Literal[False] = False,
) -> tuple[ModelOutputThunk | Any, ContextT]: ...


@overload
async def atransform(
    obj: Any,
    transformation: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: Literal[True],
) -> tuple[ModelOutputThunk | Any, Context]: ...


@overload
async def atransform(
    obj: Any,
    transformation: str,
    context: Context,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: bool,
) -> tuple[ModelOutputThunk | Any, Context]: ...


async def atransform(
    obj: Any,
    transformation: str,
    context: ContextT,
    backend: Backend,
    *,
    format: type[BaseModelSubclass] | None = None,
    model_options: dict | None = None,
    allow_context_type_change: bool = False,
) -> tuple[ModelOutputThunk | Any, Context]:
    """Transform method for creating a new object with the transformation applied.

    Args:
        obj: The object to be queried. It should be an instance of MObject or can be converted to one if necessary.
        transformation:  The string representing the query to be executed against the object.
        context: the context being used as a history from which to generate the response.
        backend: the backend used to generate the response.
        format: format for output parsing; usually not needed with transform.
        model_options: Model options to pass to the backend.
        allow_context_type_change: if True, permits the returned context to be a different `Context` subtype than `context`. By default (False), a differing type raises `ContextTypeMismatchError`.

    Returns:
        tuple[ModelOutputThunk | Any, Context]: The result of the transformation and updated context.
        If no tools were called, the first element will always be ModelOutputThunk. If a tool was called,
        the first element will be the return type of the function called, usually the type of the object passed in.

    Raises:
        ContextTypeMismatchError: if the returned context type differs from the input context type and `allow_context_type_change` is `False`.
    """
    if not isinstance(obj, MObjectProtocol):
        obj = mify(obj)

    assert isinstance(obj, MObjectProtocol)
    t = obj.get_transform_object(transformation)

    # Check that your model / backend supports tool calling.
    # This might throw an error when tools are provided but can't be handled by one or the other.
    transformed, new_ctx = await aact(
        t,
        context=context,
        backend=backend,
        # Explicitly pass `None` since this can't pass requirements.
        strategy=None,
        format=format,
        model_options=model_options,
        tool_calls=True,
        # Runtime bool — matches neither Literal overload; the impl handles it.
        allow_context_type_change=allow_context_type_change,  # type: ignore[call-overload]
        await_result=True,  # Must be computed for tool calls.
    )

    tools = await acall_tools(transformed, backend)

    # Transform only supports calling one tool call since it cannot currently synthesize multiple outputs.
    # Attempt to choose the best one to call.
    chosen_tool: ToolMessage | None = None
    if len(tools) == 1:
        # Only one function was called. Choose that one.
        chosen_tool = tools[0]

    elif len(tools) > 1:
        for output in tools:
            if type(output._tool_output) is type(obj):
                chosen_tool = output
                break

        if chosen_tool is None:
            chosen_tool = tools[0]

        MelleaLogger.get_logger().warning(
            f"multiple tool calls returned in transform of {obj} with description '{transformation}'; picked `{chosen_tool.name}`"
            # type: ignore
        )

    if chosen_tool:
        # Tell the user the function they should've called if no generated values were added.
        if len(chosen_tool._tool.args.keys()) == 0:
            MelleaLogger.get_logger().warning(
                f"the transform of {obj} with transformation description '{transformation}' resulted in a tool call with no generated arguments; consider calling the function `{chosen_tool._tool.name}` directly"
            )

        new_ctx = new_ctx.add(chosen_tool)
        MelleaLogger.get_logger().info(
            "added a tool message from transform to the context"
        )
        return chosen_tool._tool_output, new_ctx

    return transformed, new_ctx


def _parse_and_clean_image_args(
    images_: list[ImageBlock | ImageUrlBlock] | list[PILImage.Image] | None = None,
) -> list[ImageBlock | ImageUrlBlock] | None:
    images: list[ImageBlock | ImageUrlBlock] | None = None
    if images_ is not None:
        assert isinstance(images_, list), "Images should be a list or None."

        if len(images_) > 0:
            if isinstance(images_[0], PILImage.Image):
                images = [
                    ImageBlock.from_pil_image(i)
                    for i in images_
                    if isinstance(i, PILImage.Image)
                ]
            else:
                images = images_  # type: ignore
            assert isinstance(images, list)
            assert all(isinstance(i, (ImageBlock, ImageUrlBlock)) for i in images), (
                "All images should be ImageBlock or ImageUrlBlock instances."
            )
        else:
            images = None
    return images


def call_tools(result: ModelOutputThunk, backend: Backend) -> list[ToolMessage]:
    """Call all the tools requested in a result's tool calls object.

    This is a low-level primitive for executing tool calls from model output. It fires
    tool_pre_invoke and tool_post_invoke hooks, allowing plugins to observe and modify
    tool execution. Higher-level APIs like `act()` or `instruct()` generate tool calls
    but do not execute them—use this function to execute the generated tools. Use this
    primitive when implementing a custom session or agentic loop where you handle both
    tool execution and context management explicitly.

    Args:
        result: A ModelOutputThunk containing tool calls to execute.
        backend: The backend used to format tool outputs.

    Returns:
        list[ToolMessage]: A list of ToolMessage objects, one per tool call. May be empty
            if no tool calls were present. Each ToolMessage contains the tool name,
            arguments, raw output, and formatted content.

    Example:
        ```python
        from mellea.stdlib.functional import call_tools

        result, ctx = instruct("...", context, backend, tool_calls=True)
        tool_messages = call_tools(result, backend)
        for tool_msg in tool_messages:
            ctx = ctx.add(tool_msg)
        ```

    See Also:
        - `acall_tools`: Async version of this function.
        - Hook Types: `TOOL_PRE_INVOKE`, `TOOL_POST_INVOKE` in `mellea.plugins.types`.
    """
    return _run_async_in_thread(acall_tools(result, backend))


async def acall_tools(result: ModelOutputThunk, backend: Backend) -> list[ToolMessage]:
    """Async version of call_tools; executes all tool calls with hook support.

    Fires tool_pre_invoke and tool_post_invoke hooks before and after tool execution,
    allowing plugins to observe and modify the execution flow. Higher-level APIs like
    `aact()` or `ainstruct()` generate tool calls but do not execute them—use this
    function to execute the generated tools. Tool calls execute sequentially; use this
    primitive when implementing custom agentic loops with explicit context management.

    Args:
        result: A ModelOutputThunk containing tool calls to execute.
        backend: The backend used to format tool outputs.

    Returns:
        list[ToolMessage]: A list of ToolMessage objects, one per tool call. May be empty
            if no tool calls were present.

    See Also:
        - `call_tools`: Synchronous version of this function.
        - Hook Types: `TOOL_PRE_INVOKE`, `TOOL_POST_INVOKE` in `mellea.plugins.types`.
    """
    outputs: list[ToolMessage] = []
    tool_calls = result.tool_calls
    if not tool_calls:
        return outputs

    for tool in tool_calls:
        name = tool.name
        control_flow = is_internal_tool(name)
        tool_invocation_id = str(uuid.uuid4())

        # --- tool_pre_invoke ---
        if has_plugins(HookType.TOOL_PRE_INVOKE):
            pre_payload = ToolPreInvokePayload(
                tool_invocation_id=tool_invocation_id,
                model_tool_call=tool,
                is_control_flow=control_flow,
            )
            _, pre_payload = await invoke_hook(
                HookType.TOOL_PRE_INVOKE, pre_payload, backend=backend
            )
            if pre_payload.model_tool_call is not tool and isinstance(
                pre_payload.model_tool_call, ModelToolCall
            ):
                tool = pre_payload.model_tool_call

        # --- execute the tool ---
        t0 = time.monotonic()
        success = True
        error: Exception | None = None
        try:
            output = tool.call_func()
        except Exception as e:
            output = e
            success = False
            error = e
        latency_ms = int((time.monotonic() - t0) * 1000)

        # Default to the output. Attempt to properly print it. If that doesn't result in a str,
        # stringify it.
        content = str(output)
        if isinstance(backend, FormatterBackend):
            content = backend.formatter.print(output)  # type: ignore
            content = str(content)

        tool_msg = ToolMessage(
            role="tool",
            content=content,
            tool_output=output,
            name=name,
            args=tool.args,
            tool=tool,
        )

        # --- tool_post_invoke ---
        if has_plugins(HookType.TOOL_POST_INVOKE):
            post_payload = ToolPostInvokePayload(
                tool_invocation_id=tool_invocation_id,
                model_tool_call=tool,
                tool_output=output,
                tool_message=tool_msg,
                execution_time_ms=latency_ms,
                success=success,
                error=error,
                is_control_flow=control_flow,
            )
            _, post_payload = await invoke_hook(
                HookType.TOOL_POST_INVOKE, post_payload, backend=backend
            )
            # If a plugin modified tool_output, reformat and rebuild the ToolMessage
            if post_payload.tool_output is not output:
                output = post_payload.tool_output
                content = str(output)
                if isinstance(backend, FormatterBackend):
                    content = backend.formatter.print(output)  # type: ignore
                    content = str(content)
                tool_msg = ToolMessage(
                    role="tool",
                    content=content,
                    tool_output=output,
                    name=name,
                    args=tool.args,
                    tool=tool,
                )

        outputs.append(tool_msg)

    return outputs


# --- Backward compatibility: deprecated underscore-prefixed versions ---

# These are aliases for the public API. Use call_tools() and acall_tools() directly.
# The underscore versions are deprecated and will be removed in a future major release.
# See: https://github.com/generative-computing/mellea/discussions/1460
#
# Migration: Replace _call_tools with call_tools, _acall_tools with acall_tools
# Example:
#   from mellea.stdlib.functional import _call_tools  # ❌ old
#   from mellea.stdlib.functional import call_tools   # ✓ new
_call_tools = call_tools
_acall_tools = acall_tools


# --- map / accumulate / reduce over LLM calls ---

ItemT = TypeVar("ItemT")
OutT = TypeVar("OutT")
StateT = TypeVar("StateT")

MapStep = Callable[[ItemT, Context, Backend], tuple[OutT, Context]]
AMapStep = Callable[[ItemT, Context, Backend], Awaitable[tuple[OutT, Context]]]
AccumulateStep = Callable[[ItemT, StateT, Backend], tuple[OutT, StateT]]
AAccumulateStep = Callable[[ItemT, StateT, Backend], Awaitable[tuple[OutT, StateT]]]


def _check(items: object, parallelism: int = 1, fan_in: int = 2) -> None:
    """Validate the arguments shared by the map, accumulate and reduce functions."""
    if isinstance(items, (str, bytes)):
        raise TypeError("items must be an iterable of items, not str or bytes")
    if parallelism < 1:
        raise ValueError("workers / concurrency must be >= 1")
    if fan_in < 2:
        raise ValueError("fan_in must be >= 2")


async def _aiter(items: Iterable[ItemT] | AsyncIterable[ItemT]) -> AsyncIterator[ItemT]:
    if isinstance(items, AsyncIterable):
        async for item in items:
            yield item
    else:
        for item in items:
            yield item


def prompt_each(
    step: MapStep[ItemT, OutT],
    items: Iterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    workers: int = 1,
) -> Iterator[OutT]:
    """Call `step` on every item and yield the outputs lazily, in input order.

    Nothing runs until iteration starts. At most `workers` calls run at once and up
    to `2 * workers` items are queued ahead of the consumer. Every step receives the
    same `context`; the context each step returns is discarded. To stop early, wrap
    the result in `contextlib.closing`: queued calls never start, and running calls
    finish and are discarded. Use a backend through either the sync or the async
    interface, not both.

    Args:
        step: Function `(item, context, backend) -> (output, context)`, usually a
            wrapper around `instruct`.
        items: The items to process; consumed once.
        context: Base context passed to every step.
        backend: Backend passed to every step.
        workers: Maximum number of concurrent calls.

    Returns:
        Iterator[OutT]: The step outputs, in input order.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `workers` is less than 1.
    """
    _check(items, workers)

    def run() -> Iterator[OutT]:
        pool = ThreadPoolExecutor(workers)
        pending = deque[Any]()
        try:
            for item in items:
                pending.append(pool.submit(step, item, context, backend))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()[0]
            while pending:
                yield pending.popleft().result()[0]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return run()


def aprompt_each(
    step: AMapStep[ItemT, OutT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    concurrency: int = 1,
) -> AsyncIterator[OutT]:
    """Async version of `prompt_each`.

    At most `concurrency` calls run at once. To stop early, wrap the result in
    `contextlib.aclosing`: queued calls never start and running calls are cancelled.
    A step that uses a non-`SimpleContext` should pass
    `silence_context_type_warning=True` to `aact` / `ainstruct`.

    Args:
        step: Coroutine function `(item, context, backend) -> (output, context)`.
        items: The items to process, sync or async; consumed once.
        context: Base context passed to every step.
        backend: Backend passed to every step.
        concurrency: Maximum number of concurrent calls.

    Returns:
        AsyncIterator[OutT]: The step outputs, in input order.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `concurrency` is less than 1.
    """
    _check(items, concurrency)

    async def run() -> AsyncIterator[OutT]:
        sem = asyncio.Semaphore(concurrency)

        async def call(item: ItemT) -> OutT:
            async with sem:
                return (await step(item, context, backend))[0]

        pending = deque[asyncio.Task[OutT]]()
        try:
            async for item in _aiter(items):
                pending.append(asyncio.create_task(call(item)))
                if len(pending) >= 2 * concurrency:
                    yield await pending.popleft()
            while pending:
                yield await pending.popleft()
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)  # cleanup only

    return run()


def prompt_accumulate(
    step: AccumulateStep[ItemT, StateT, OutT],
    items: Iterable[ItemT],
    initial: StateT,
    backend: Backend,
) -> Iterator[OutT]:
    """Call `step` on each item in order, passing each call the previous state.

    Sequential and lazy: each `next()` makes exactly one call.

    Args:
        step: Function `(item, state, backend) -> (output, next_state)`.
        items: The items to process; consumed once.
        initial: The state passed to the first call.
        backend: Backend passed to every step.

    Returns:
        Iterator[OutT]: The step outputs, in input order.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
    """
    _check(items)
    pairs = accumulate(
        items,
        lambda acc, item: step(item, acc[1], backend),
        initial=cast(tuple[Any, Any], (None, initial)),
    )
    return (out for out, _ in islice(pairs, 1, None))


def aprompt_accumulate(
    step: AAccumulateStep[ItemT, StateT, OutT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    initial: StateT,
    backend: Backend,
) -> AsyncIterator[OutT]:
    """Async version of `prompt_accumulate`.

    Args:
        step: Coroutine function `(item, state, backend) -> (output, next_state)`.
        items: The items to process, sync or async; consumed once.
        initial: The state passed to the first call.
        backend: Backend passed to every step.

    Returns:
        AsyncIterator[OutT]: The step outputs, in input order.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
    """
    _check(items)

    async def run() -> AsyncIterator[OutT]:
        state = initial
        async for item in _aiter(items):
            out, state = await step(item, state, backend)
            yield out

    return run()


def prompt_reduce(
    step: MapStep[Sequence[ItemT], OutT],
    items: Iterable[ItemT],
    context: Context,
    backend: Backend,
) -> OutT:
    """Call `step` once on all `items` and return its output.

    Args:
        step: Function `(group, context, backend) -> (result, context)`.
        items: The items to reduce; consumed once.
        context: Context passed to the step.
        backend: Backend passed to the step.

    Returns:
        OutT: The step's output.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `items` is empty.
    """
    _check(items)
    group = list(items)
    if not group:
        raise ValueError("items must not be empty")
    return step(group, context, backend)[0]


async def aprompt_reduce(
    step: AMapStep[Sequence[ItemT], OutT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    context: Context,
    backend: Backend,
) -> OutT:
    """Async version of `prompt_reduce`; argument errors raise on `await`.

    Args:
        step: Coroutine function `(group, context, backend) -> (result, context)`.
        items: The items to reduce, sync or async; consumed once.
        context: Context passed to the step.
        backend: Backend passed to the step.

    Returns:
        OutT: The step's output.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `items` is empty.
    """
    _check(items)
    group = [item async for item in _aiter(items)]
    if not group:
        raise ValueError("items must not be empty")
    return (await step(group, context, backend))[0]


def prompt_tree_reduce(
    step: MapStep[Sequence[ItemT], ItemT],
    items: Iterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    fan_in: int,
    workers: int = 1,
) -> ItemT:
    """Reduce `items` to one value by repeatedly reducing groups of `fan_in`.

    Splits the items into ordered groups of `fan_in`, reduces each group with `step`
    (one `prompt_each` per level) and repeats on the results until one value remains.
    `step` is called on every group, including a group of one, and must not depend on
    how items are grouped; otherwise use `prompt_reduce`.

    Args:
        step: Function `(group, context, backend) -> (element, context)` returning the
            same type it receives.
        items: The items to reduce; consumed once.
        context: Context passed to every step.
        backend: Backend passed to every step.
        fan_in: Group size; at least 2.
        workers: Maximum number of concurrent calls per level.

    Returns:
        ItemT: The single remaining value.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `items` is empty, `fan_in` is less than 2 or `workers` is less
            than 1.
    """
    _check(items, workers, fan_in)
    level = list(items)
    if not level:
        raise ValueError("items must not be empty")
    while True:
        groups = [level[i : i + fan_in] for i in range(0, len(level), fan_in)]
        level = list(prompt_each(step, groups, context, backend, workers=workers))
        if len(level) == 1:
            return level[0]


async def aprompt_tree_reduce(
    step: AMapStep[Sequence[ItemT], ItemT],
    items: Iterable[ItemT] | AsyncIterable[ItemT],
    context: Context,
    backend: Backend,
    *,
    fan_in: int,
    concurrency: int = 1,
) -> ItemT:
    """Async version of `prompt_tree_reduce`; argument errors raise on `await`.

    Args:
        step: Coroutine function `(group, context, backend) -> (element, context)`
            returning the same type it receives.
        items: The items to reduce, sync or async; consumed once.
        context: Context passed to every step.
        backend: Backend passed to every step.
        fan_in: Group size; at least 2.
        concurrency: Maximum number of concurrent calls per level.

    Returns:
        ItemT: The single remaining value.

    Raises:
        TypeError: If `items` is a `str` or `bytes`.
        ValueError: If `items` is empty, `fan_in` is less than 2 or `concurrency` is
            less than 1.
    """
    _check(items, concurrency, fan_in)
    level = [item async for item in _aiter(items)]
    if not level:
        raise ValueError("items must not be empty")
    while True:
        groups = [level[i : i + fan_in] for i in range(0, len(level), fan_in)]
        level = [
            x
            async for x in aprompt_each(
                step, groups, context, backend, concurrency=concurrency
            )
        ]
        if len(level) == 1:
            return level[0]
