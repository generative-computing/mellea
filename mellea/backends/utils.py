# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared utility functions used across formatter-based backend implementations.

Provides `to_chat`, which converts a `Context` and a `Component` action into
the list of role/content dicts expected by `apply_chat_template`; and
`to_tool_calls`, which parses a raw model output string into validated
`ModelToolCall` objects. These helpers are consumed internally by all
`FormatterBackend` subclasses.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..core import Context, MelleaLogger, ModelToolCall, Span
from ..core.base import AbstractMelleaTool, ModelOutputThunk
from ..formatters import ChatFormatter
from ..helpers import has_user_content, merge_provider_fields
from ..stdlib.components import Message
from .tools import _parse_tool_calls, validate_tool_arguments

# Chat = dict[Literal["role", "content"], str] # external apply_chat_template type hint is weaker
# Chat = dict[str, str | list[dict[str, Any]] ] # for multi-modal models
Chat = dict[str, str]


def get_value(obj: Any, key: str) -> Any:
    """Get value from dict or object attribute.

    Args:
        obj: Dict or object
        key: Key or attribute name

    Returns:
        Value if found, None otherwise
    """
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def populate_response_metadata_openai_shape(
    mot: ModelOutputThunk, response: Any
) -> None:
    """Populate response-side fields on `mot.generation` from an OpenAI-shaped response.

    Sets `response_model`, `response_id`, and `finish_reasons` from a
    chat-completion response. Reads `response.model`, `response.id`, and
    `response.choices[*].finish_reason`, tolerating both dict and object
    access. Silently no-ops on fields the response does not carry. Backends
    whose response shape diverges from the OpenAI shape (e.g. Ollama's
    `done_reason`, no `choices`) populate `mot.generation` directly instead
    of calling this helper.

    Args:
        mot: The `ModelOutputThunk` whose `generation` field to populate.
        response: Provider response; dict or object with OpenAI-style fields.
    """
    if response is None:
        return

    mot.generation.response_model = get_value(response, "model")
    mot.generation.response_id = get_value(response, "id")
    choices = get_value(response, "choices") or []
    finish_reasons = [r for c in choices if (r := get_value(c, "finish_reason"))]
    if finish_reasons:
        mot.generation.finish_reasons = finish_reasons


def to_chat(
    action: Span, ctx: Context, formatter: ChatFormatter, system_prompt: str | None
) -> list[Chat]:
    """Converts a context and an action into a series of dicts to be passed to apply_chat_template.

    This function is used by local inference backends.

    Args:
        action: The next component or CBlock to generate output for.
        ctx: The current conversation context.
        formatter: The chat formatter used to convert context and action to messages.
        system_prompt: Optional system prompt to prepend; overrides any system message in the context.

    Returns:
        List of role/content dicts suitable for `apply_chat_template`.

    Raises:
        ValueError: If the assembled conversation carries no user-role
            content, which would send the model a blank prompt.
    """
    assert ctx.is_chat_context

    linearized_ctx = ctx.view_for_generation()
    assert linearized_ctx is not None, (
        "If ctx.is_chat_context, then the context should be linearizable."
    )
    ctx_as_message_list: list[Message] = formatter.to_chat_messages(linearized_ctx)
    # add action
    ctx_as_message_list.extend(formatter.to_chat_messages([action]))

    # Refuse to send an empty user prompt, matching the guard the other chat
    # backends enforce. See `has_user_content` for why whitespace-only text
    # still counts as empty.
    if not has_user_content(ctx_as_message_list):
        raise ValueError(
            "Refusing to call the model: no user-role content in the assembled "
            "conversation. This usually means a stateless context (e.g. "
            "SimpleContext) was combined with an empty or whitespace-only "
            "action; recorded turns are not forwarded to the model."
        )

    # NOTE: `self.formatter.to_chat_messages` explicitly skips `Message` objects. However, we need
    # to print `Message`s to correctly serialize any documents with the message. Do the printing here.
    # NOTE: `Message.thinking` is forwarded as `reasoning_content` (the key Granite/Qwen3
    # templates consume) for every assistant turn that has it. Granite's own chat template
    # (not a turn-type check) then decides whether to keep or strip it: reasoning survives
    # only for a turn at or after the most recent user message (`last_user_idx` /
    # `truncate_history_thinking`, defaulted True and never overridden by mellea), and is
    # stripped for anything from an earlier exchange, tool-call or not. In mellea's typical
    # flow a tool-call turn has no intervening user message before its continuation, so it
    # tends to survive, and a plain turn from a prior exchange tends not to — but that's a
    # consequence of the recency rule, not a tool-call/plain-turn distinction Mellea enforces
    # (unlike #1201's cross-backend `should_replay_reasoning`, which HF does not call). See
    # test_rendered_prompt_*_turn in test_huggingface_thinking.py.
    ctx_as_conversation: list = []
    for m in ctx_as_message_list:
        msg_dict: dict = {"role": m.role, "content": formatter.print(m)}
        # Honor component-declared tool metadata. HF chat templates expect the
        # OpenAI-ish id/type/function shape, so pass `tool_calls` verbatim; a
        # `role="tool"` turn references its originating call via `tool_call_id`.
        if m.tool_calls:
            msg_dict["tool_calls"] = m.tool_calls
        if m.tool_call_id:
            msg_dict["tool_call_id"] = m.tool_call_id
        if m.role == "assistant" and m.thinking:
            msg_dict["reasoning_content"] = m.thinking
        # Merge any author-declared provider fields (Mellea's known fields win;
        # a mismatched target raises). Must run after the known fields are set.
        msg_dict = merge_provider_fields(msg_dict, m.provider_fields, "huggingface")
        ctx_as_conversation.append(msg_dict)

    # Check that we ddin't accidentally end up with CBlocks. Only string values can
    # carry a stray `CBlock` repr; tool metadata (lists/None) is skipped.
    for msg in ctx_as_conversation:
        for v in msg.values():
            if isinstance(v, str) and "CBlock" in v:
                MelleaLogger.get_logger().error(
                    f"Found the string `CBlock` in what should've been a stringified context: {ctx_as_conversation}"
                )

    # handle custom system prompts. It's important that we do this before the _parse_and_**clean**_model_options step.
    if system_prompt is not None:
        system_msg: Chat = {"role": "system", "content": system_prompt}
        ctx_as_conversation.insert(0, system_msg)

    return ctx_as_conversation


def _decode_text_args(
    args: Mapping[str, Any], properties: Mapping[str, Any], required: Sequence[str]
) -> dict[str, Any]:
    """Decode XML-call values that stand for a list, dict or None.

    The template writes lists and dicts as JSON and `None` as `None`. `None` or
    `null` becomes None only for an optional parameter that can take it; other
    scalars are left to `validate_tool_arguments`.

    Args:
        args: The call's arguments, as parsed from the model output.
        properties: The tool schema's `properties`.
        required: The tool schema's `required` parameter names.

    Returns:
        A new dict with the decoded values; `args` is not modified.
    """
    decoded = dict(args)
    for name, value in args.items():
        if not isinstance(value, str):
            continue
        schema = properties.get(name) or {}
        # `type` may be a list, at the top level or in an `anyOf` branch.
        types: set[Any] = set()
        for branch in [schema, *schema.get("anyOf", [])]:
            declared = branch.get("type")
            types.update(declared if isinstance(declared, list) else [declared])
        if value.strip() in ("None", "null"):
            # Nullable, or optional with no non-None default (a None default isn't emitted).
            if name not in required and ("null" in types or "default" not in schema):
                decoded[name] = None
            continue
        if not types & {"object", "array"}:
            continue
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            # Left for validate_tool_arguments to report.
            continue
        if isinstance(parsed, dict | list):
            decoded[name] = parsed
    return decoded


def to_tool_calls(
    tools: dict[str, AbstractMelleaTool], decoded_result: str
) -> list[ModelToolCall] | None:
    """Parse a tool call string.

    Args:
        tools: Mapping of tool name to the corresponding `AbstractMelleaTool` object.
        decoded_result: Raw model output string that may contain tool call markup.

    Returns:
        List of validated `ModelToolCall` in the order parsed (XML-format calls
        first, then JSON), or `None` if no tool calls were found.
    """
    model_tool_calls: list[ModelToolCall] = []
    parsed, unparsed = _parse_tool_calls(decoded_result)
    if unparsed:
        MelleaLogger.get_logger().warning(
            f"model output contains {unparsed} <tool_call> block(s) that could "
            "not be parsed as a tool call"
        )
    for tool_name, tool_args, from_xml in parsed:
        func = tools.get(tool_name)
        if func is None:
            MelleaLogger.get_logger().warning(
                f"model attempted to call a non-existing function: {tool_name}"
            )
            continue

        # Clean up the function args slightly. Some models seem to
        # hallucinate parameters when none are required.
        parameters = func.as_json_tool["function"]["parameters"]
        param_map = parameters["properties"]
        if tool_args == parameters:
            # The model echoed the schema, not a call.
            continue
        if len(param_map) == 0:
            tool_args = {}
        elif from_xml:  # only XML values arrive as text
            tool_args = _decode_text_args(
                tool_args, param_map, parameters.get("required") or []
            )

        # Validate and coerce argument types
        validated_args = validate_tool_arguments(func, tool_args, strict=False)
        model_tool_calls.append(ModelToolCall(tool_name, func, validated_args))

    if len(model_tool_calls) > 0:
        return model_tool_calls
    return None
