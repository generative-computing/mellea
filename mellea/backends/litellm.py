# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A generic LiteLLM compatible backend that wraps around the openai python sdk."""

import asyncio
import datetime
import functools
import json
from collections.abc import Coroutine, Sequence
from typing import Any

try:
    import litellm
    import litellm.litellm_core_utils
    import litellm.litellm_core_utils.get_supported_openai_params
except ImportError as e:
    raise ImportError(
        "The LiteLLM backend requires extra dependencies. "
        'Please install them with: pip install "mellea[litellm]"'
    ) from e


from ..backends import model_ids
from ..core import (
    BaseModelSubclass,
    C,
    CBlock,
    Component,
    Context,
    GenerateLog,
    GenerateType,
    MelleaLogger,
    ModelOutputThunk,
    ModelToolCall,
    RawProviderResponse,
)
from ..core.base import AbstractMelleaTool
from ..formatters import ChatFormatter, TemplateFormatter
from ..helpers import (
    DEFAULT_CHUNK_TIMEOUT,
    chat_completion_delta_merge,
    extract_model_tool_requests,
    get_current_event_loop,
    has_user_content,
    is_vllm_server_with_structured_output,
    message_to_openai_message,
    prefetch_audio_urls,
    send_to_queue,
    should_replay_reasoning,
)
from ..stdlib.components import Message
from ..stdlib.requirements import ALoraRequirement
from ..telemetry.context import generate_request_id, with_context
from .backend import FormatterBackend
from .model_options import ModelOption
from .tools import (
    add_tools_from_context_actions,
    add_tools_from_model_options,
    convert_tools_to_json,
    validate_tool_arguments,
)
from .utils import populate_response_metadata_openai_shape

format: None = None  # typing this variable in order to shadow the global format function and ensure mypy checks for errors


class LiteLLMBackend(FormatterBackend):
    """A generic LiteLLM compatible backend.

    Args:
        model_id (str): The LiteLLM model identifier string; typically
            `"<provider>/<model_creator>/<model_name>"`.
        formatter (ChatFormatter | None): Formatter for rendering components.
            Defaults to a `TemplateFormatter`. Only `LocalHFBackend` supports
            LLMON, so an `LLMONFormatter` or a registered LLMON model raises
            `ValueError`.
        base_url (str | None): Base URL for the LLM API endpoint. When set,
            forwarded as `api_base` to LiteLLM. When `None` (default),
            LiteLLM infers the endpoint from the model prefix (e.g.
            `ollama_chat/` → localhost:11434, `anthropic/` → Anthropic API).
            Use `None` for cloud providers; set explicitly for local servers
            such as vLLM or a non-default Ollama port.
        model_options (dict | None): Default model options applied to every
            generation request. Per-call options take precedence. Use
            `{ModelOption.THINKING: False}` here to suppress the think block
            on models that enable it by default.

    Attributes:
        to_mellea_model_opts_map (dict): Mapping from backend-specific option names to
            Mellea `ModelOption` sentinel keys.
        from_mellea_model_opts_map (dict): Mapping from Mellea `ModelOption` sentinel
            keys to backend-specific option names.
    """

    def __init__(
        self,
        model_id: str = "ollama_chat/" + str(model_ids.IBM_GRANITE_4_2_3B.ollama_name),
        formatter: ChatFormatter | None = None,
        base_url: str | None = None,
        model_options: dict | None = None,
    ):
        """Initialize a LiteLLM-compatible backend for the given model ID and endpoint."""
        super().__init__(
            model_id=model_id,
            formatter=(
                formatter
                if formatter is not None
                else TemplateFormatter(model_id=model_id)
            ),
            model_options=model_options,
        )

        assert isinstance(model_id, str), "Model ID must be a string."
        self._model_id = model_id
        self._provider: str = "litellm"

        # _explicit_base_url tracks whether the caller provided a base_url.
        # api_base is only forwarded to litellm when explicit — otherwise litellm
        # infers the endpoint from the model prefix (correct for cloud providers).
        self._explicit_base_url = base_url is not None
        self._base_url = (
            base_url if base_url is not None else "http://localhost:11434/v1"
        )
        # Per-api_base cache of the vLLM version probe for raw structured output.
        self._raw_structured_outputs: dict[str, bool] = {}

        # A mapping of common options for this backend mapped to their Mellea ModelOptions equivalent.
        # These are usually values that must be extracted before hand or that are common among backend providers.
        # OpenAI has some deprecated parameters. Those map to the same mellea parameter, but
        # users should only be specifying a single one in their request.
        self.to_mellea_model_opts_map = {
            "system": ModelOption.SYSTEM_PROMPT,
            "reasoning_effort": ModelOption.THINKING,
            "seed": ModelOption.SEED,
            "max_completion_tokens": ModelOption.MAX_NEW_TOKENS,
            "max_tokens": ModelOption.MAX_NEW_TOKENS,
            "tools": ModelOption.TOOLS,
            "functions": ModelOption.TOOLS,
            "stream": ModelOption.STREAM,
            "stop": ModelOption.STOP_SEQUENCES,
        }

        # A mapping of Mellea specific ModelOptions to the specific names for this backend.
        # These options should almost always be a subset of those specified in the `to_mellea_model_opts_map`.
        # Usually, values that are intentionally extracted while prepping for the backend generate call
        # will be omitted here so that they will be removed when model_options are processed
        # for the call to the model. For LiteLLM, this dict might change slightly depending on the provider.
        self.from_mellea_model_opts_map = {
            ModelOption.SEED: "seed",
            ModelOption.MAX_NEW_TOKENS: "max_completion_tokens",
            ModelOption.STREAM: "stream",
            ModelOption.STOP_SEQUENCES: "stop",
        }

        self._past_event_loops: set[int] = set()

        # Construction-time `extra_body` in the generic `model_options` dict must
        # not outrank a per-call `ModelOption.THINKING`. Fold it into a dedicated
        # lowest-priority tier now and exclude it from `self.model_options` in
        # `_simplify_and_merge`, so it can no longer re-enter the per-call
        # precedence chain as if it were caller-supplied `extra_body` (#1617).
        construction_extra_body = self.model_options.get("extra_body")
        self._default_extra_body: dict = (
            dict(construction_extra_body)
            if isinstance(construction_extra_body, dict)
            else {}
        )

    def __repr__(self) -> str:
        """Return a useful string representation for debugging."""
        base_url_repr = self._base_url if self._explicit_base_url else None
        return (
            f"{self.__class__.__name__}("
            f"model_id={self._model_id!r}, "
            f"base_url={base_url_repr!r})"
        )

    def __str__(self) -> str:
        """Return a useful string representation for debugging."""
        return repr(self)

    async def _generate_from_context(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[ModelOutputThunk[C], Context]:
        """Generate a completion for `action` given `ctx` via the LiteLLM chat API.

        Delegates to `_generate_from_chat_context_standard`. Only chat contexts are
        supported; raises `NotImplementedError` otherwise.

        Args:
            action (Component[C] | CBlock): The component or content block to generate
                a completion for.
            ctx (Context): The current generation context (must be a chat context).
            format (type[BaseModelSubclass] | None): Optional Pydantic model class for
                structured/constrained output decoding.
            model_options (dict | None): Per-call model options that override the
                backend's defaults.
            tool_calls (bool): If `True`, expose available tools to the model and
                parse tool-call responses.

        Raises:
            NotImplementedError: If `ctx` is not a chat context.
            ValueError: If no user-role message has non-whitespace text,
                images, audio, or documents.

        Returns:
            tuple[ModelOutputThunk[C], Context]: A thunk holding the (lazy) model output
                and an updated context that includes `action` and the new output.
        """
        assert ctx.is_chat_context, NotImplementedError(
            "The Openai backend only supports chat-like contexts."
        )

        _model_id_str = str(getattr(self, "model_id", "unknown"))
        with with_context(request_id=generate_request_id(), model_id=_model_id_str):
            mot = await self._generate_from_chat_context_standard(
                action,
                ctx,
                _format=format,
                model_options=model_options,
                tool_calls=tool_calls,
            )

        return mot, ctx.add(action).add(mot)

    def _simplify_and_merge(
        self, model_options: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Simplifies model_options to use the Mellea specific ModelOption.Option and merges the backend's model_options with those passed into this call.

        Rules:
        - Within a model_options dict, existing keys take precedence. This means remapping to mellea specific keys will maintain the value of the mellea specific key if one already exists.
        - When merging, the keys/values from the dictionary passed into this function take precedence.

        Because this function simplifies and then merges, non-Mellea keys from the passed in model_options will replace
        Mellea specific keys from the backend's model_options.

        Args:
            model_options: the model_options for this call

        Returns:
            a new dict
        """
        # `extra_body` is excluded here: it was already folded into
        # `_default_extra_body` at construction time (see `__init__`), so
        # merging it again would let it re-enter the per-call precedence
        # chain and outrank a per-call `ModelOption.THINKING`.
        backend_model_opts = ModelOption.replace_keys(
            {k: v for k, v in self.model_options.items() if k != "extra_body"},
            self.to_mellea_model_opts_map,
        )

        if model_options is None:
            return backend_model_opts

        generate_call_model_opts = ModelOption.replace_keys(
            model_options, self.to_mellea_model_opts_map
        )
        merged = ModelOption.merge_model_options(
            backend_model_opts, generate_call_model_opts
        )
        return merged

    def _make_backend_specific_and_remove(
        self, model_options: dict[str, Any]
    ) -> dict[str, Any]:
        """Maps specified Mellea specific keys to their backend specific version and removes any remaining Mellea keys.

        Additionally, logs any params unknown to litellm and any params that are openai specific but not supported by this model/provider.

        Args:
            model_options: the model_options for this call

        Returns:
            a new dict
        """
        # We set `drop_params=True` which will drop non-supported openai params; check for non-openai
        # params that might cause errors and log which openai params aren't supported here.
        # See https://docs.litellm.ai/docs/completion/input.
        supported_params_list = litellm.litellm_core_utils.get_supported_openai_params.get_supported_openai_params(
            self._model_id
        )
        supported_params = (
            set(supported_params_list) if supported_params_list is not None else set()
        )

        # LiteLLM specific remappings (typically based on provider). There's a few cases where the provider accepts
        # different parameters than LiteLLM says it does. Here's a few rules that help in those scenarios.
        model_opts_remapping = self.from_mellea_model_opts_map.copy()
        if (
            "max_completion_tokens" not in supported_params
            and "max_tokens" in supported_params
        ):
            # Scenario hit by Watsonx. LiteLLM believes Watsonx doesn't accept "max_completion_tokens" even though
            # OpenAI compatible endpoints should accept both (and Watsonx does accept both).
            model_opts_remapping[ModelOption.MAX_NEW_TOKENS] = "max_tokens"

        for opt, field in (
            (ModelOption.LOGITS, "generation.logits"),
            (ModelOption.RAW_LOGITS, "generation.raw_logits"),
        ):
            if model_options.get(opt) and opt not in self._warned_about:
                self._warned_about.add(opt)
                MelleaLogger.get_logger().warning(
                    f"{opt!r} is not supported by the LiteLLM backend; {field} will be None."
                )

        backend_specific = ModelOption.replace_keys(model_options, model_opts_remapping)
        backend_specific = ModelOption.remove_special_keys(backend_specific)

        # Since LiteLLM has many different providers, we add some additional parameter logging here.
        # There's two sets of parameters we have to look at:
        #   - unsupported_openai_params: standard OpenAI parameters that LiteLLM will automatically drop for us when `drop_params=True` if the provider doesn't support them.
        #   - unknown_keys: parameters that LiteLLM doesn't know about, aren't standard OpenAI parameters, and might be used by the provider. We don't drop these.
        # We want to flag both for the end user.
        standard_openai_subset = litellm.get_standard_openai_params(backend_specific)
        unknown_keys = []  # Keys that are unknown to litellm.
        unsupported_openai_params = []  # OpenAI params that are known to litellm but not supported for this model/provider.
        # Bedrock-specific pass-through params that LiteLLM accepts but doesn't list as supported OpenAI params.
        known_provider_passthrough = {
            "additional_model_request_fields",
            "additional_model_response_field_paths",
        }

        for key in backend_specific.keys():
            if key not in supported_params:
                if key in known_provider_passthrough:
                    pass  # Expected provider-specific params; no warning needed.
                elif key in standard_openai_subset:
                    # LiteLLM is pretty confident that this standard OpenAI parameter won't work.
                    unsupported_openai_params.append(key)
                else:
                    # LiteLLM doesn't make any claims about this parameter; we won't drop it but we will keep track of it..
                    unknown_keys.append(key)

        if len(unknown_keys) > 0:
            MelleaLogger.get_logger().warning(
                f"litellm allows for unknown / non-openai input params; mellea won't validate the following params that may cause issues: {', '.join(unknown_keys)}"
            )

        if len(unsupported_openai_params) > 0:
            MelleaLogger.get_logger().warning(
                f"litellm may drop the following openai keys that it doesn't seem to recognize as being supported by the current model/provider: {', '.join(unsupported_openai_params)}"
                "\nThere are sometimes false positives here."
            )

        return backend_specific

    async def _generate_from_chat_context_standard(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        _format: (
            type[BaseModelSubclass] | None
        ) = None,  # Type[BaseModelSubclass] is a class object of a subclass of BaseModel
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> ModelOutputThunk[C]:
        await self.do_generate_walk(action)

        model_opts = self._simplify_and_merge(model_options)
        linearized_context = ctx.view_for_generation()
        assert linearized_context is not None, (
            "Cannot generate from a non-linear context in a FormatterBackend."
        )
        # Convert our linearized context into a sequence of chat messages. Template formatters have a standard way of doing this.
        messages: list[Message] = self.formatter.to_chat_messages(linearized_context)

        # Add the final message.
        match action:
            case ALoraRequirement():
                raise Exception("The LiteLLM backend does not support aLoRA adapters.")
            case _:
                messages.extend(self.formatter.to_chat_messages([action]))

        # Issue #1597: refuse to send an empty user prompt; see
        # `has_user_content` for why whitespace-only text still counts as empty.
        if not has_user_content(messages):
            raise ValueError(
                "Refusing to call the model: no user-role content in the assembled "
                "conversation. This usually means a stateless context (e.g. "
                "SimpleContext) was combined with an empty or whitespace-only "
                "action; recorded turns are not forwarded to the model."
            )

        # TODO: the supports_vision function is not reliably predicting if models support vision. E.g., ollama/llava is not a vision model?
        # if any(m.images is not None for m in messages):
        #     # check if model can handle images
        #     assert litellm.supports_vision(
        #         model=self.model_id), f"Model {self.model_id} does not support vision. Please use a different model."

        conversation: list[dict] = []
        system_prompt = model_opts.get(ModelOption.SYSTEM_PROMPT, "")
        if system_prompt != "":
            conversation.append({"role": "system", "content": system_prompt})
        await prefetch_audio_urls(messages)
        replay_flags = should_replay_reasoning(messages, self._provider)
        conversation.extend(
            [
                message_to_openai_message(
                    m, self.formatter, replay_reasoning=replay, provider=self._provider
                )
                for m, replay in zip(messages, replay_flags)
            ]
        )

        extra_params: dict[str, Any] = {}
        if self._default_extra_body:
            # Seed from the construction-time tier (below the per-call
            # THINKING resolution below, and below caller-supplied extra_body
            # further down); `merge_extra_body` gives back a fresh dict (and
            # a fresh `chat_template_kwargs` sub-dict) safe to mutate below.
            extra_params["extra_body"] = ModelOption.merge_extra_body(
                {}, self._default_extra_body
            )
        if _format is not None:
            extra_params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": _format.__name__,
                    "schema": _format.model_json_schema(),  # type: ignore
                    "strict": True,
                },
            }

        # Request usage information in streaming responses
        if model_opts.get(ModelOption.STREAM, False):
            extra_params["stream_options"] = {"include_usage": True}

        # Map THINKING to the correct backend parameter(s). Two mechanisms:
        # - chat_template_kwargs.enable_thinking: vLLM/Qwen3/Gemma4 (bool toggle)
        # - reasoning_effort: LiteLLM/OpenAI-compatible (string level; True → "medium",
        #   False → "none")
        # Both are set so each server picks up whichever it understands.
        thinking = model_opts.get(ModelOption.THINKING, None)
        original_thinking = thinking  # preserve raw caller value for the generate log
        reasoning_params: dict[str, Any] = {}
        if thinking is not None:
            if type(thinking) is bool:
                ctk_body: dict[str, Any] = extra_params.get("extra_body", {}) or {}
                ctk: dict[str, Any] = ctk_body.get("chat_template_kwargs", {}) or {}
                ctk["enable_thinking"] = thinking
                ctk_body["chat_template_kwargs"] = ctk
                extra_params["extra_body"] = ctk_body
                if thinking:
                    reasoning_params["reasoning_effort"] = "medium"
                elif "ollama" in self._model_id.split("/")[0]:
                    # Ollama-served thinking models (e.g. granite4.2) default to
                    # thinking ON when reasoning_effort is absent; "none" is the
                    # OpenAI enum value their /v1 endpoint maps to think=false
                    # (Ollama >= 0.33.1). Real OpenAI/other reasoning providers
                    # reject "none", so this is scoped to Ollama-routed models
                    # (same provider-prefix check used for the streaming
                    # tool-call workaround above).
                    reasoning_params["reasoning_effort"] = "none"
            else:
                reasoning_params["reasoning_effort"] = thinking

        # Append tool call information if applicable.
        tools = self._extract_tools(action, _format, model_opts, tool_calls, ctx)
        formatted_tools = convert_tools_to_json(tools) if len(tools) > 0 else None

        model_specific_options = self._make_backend_specific_and_remove(model_opts)

        # Merge any user-supplied extra_body from model_specific_options so there is
        # a single extra_body source in extra_params (two spread dicts with the same
        # key would raise TypeError at call time).
        # Deep-merge chat_template_kwargs so enable_thinking (set above) and any
        # user-supplied chat_template_kwargs keys both survive.
        # Copy before mutating — model_specific_options holds references into the
        # caller's dict; popping from the originals would silently corrupt reused
        # model_options on the next call.
        user_extra_body = model_specific_options.pop("extra_body", None)
        if user_extra_body is not None:
            extra_params["extra_body"] = ModelOption.merge_extra_body(
                extra_params.get("extra_body") or {}, user_extra_body
            )

        # Pop api_base from model_specific_options before the call so an explicit
        # user-supplied value doesn't collide with the positional api_base kwarg;
        # let the user's value take precedence over the backend default.
        user_api_base = model_specific_options.pop("api_base", None)
        # Only forward api_base when the caller explicitly set a base_url (or model_options
        # contains one). Sending the default localhost URL to a cloud provider (Anthropic,
        # Watsonx, etc.) would override LiteLLM's provider-default endpoint inference.
        resolved_api_base = user_api_base or (
            self._base_url if self._explicit_base_url else None
        )

        if self._has_potential_event_loop_errors():
            MelleaLogger.get_logger().warning(
                "There is a known bug with litellm. This generation call may fail. If it does, you should ensure that you are either running only synchronous Mellea functions or running async Mellea functions from one asyncio.run() call."
            )

        chat_response: Coroutine[
            Any, Any, litellm.ModelResponse | litellm.ModelResponseStream  # type: ignore
        ] = litellm.acompletion(
            model=self._model_id,
            messages=conversation,
            tools=formatted_tools,
            api_base=resolved_api_base,
            drop_params=True,  # See note in `_make_backend_specific_and_remove`.
            **extra_params,
            **reasoning_params,  # type: ignore
            **model_specific_options,
        )

        output = ModelOutputThunk(None)
        output._gen.start = datetime.datetime.now()
        output._call.context = linearized_context
        output._call.action = action
        output._call.model_options = model_opts

        # Processing functions only pass the ModelOutputThunk (and current chunk of response). Bind the other vars necessary for
        # each processing step.
        output._gen.process = self.processing
        output._gen.post_process = functools.partial(
            self.post_processing,
            conversation=conversation,
            tools=tools,
            thinking=original_thinking,
            _format=_format,
        )

        # Set model/provider early so they are available in the error path
        output.generation.model = self._model_id
        output.generation.provider = self._provider
        (
            output.generation.prompt_template,
            output.generation.prompt_template_variables,
        ) = self.formatter.prompt_template_for(action)

        try:
            # To support lazy computation, will need to remove this create_task and store just the unexecuted coroutine.
            # We can also support synchronous calls by adding a flag and changing this ._gen.generate function.

            # This function should always be called from a running event loop so we don't have to worry about
            # scheduling the task to a specific event loop here.
            output._gen.generate = asyncio.create_task(
                send_to_queue(
                    chat_response,
                    output,
                    chunk_timeout=model_opts.get(
                        ModelOption.STREAM_TIMEOUT, DEFAULT_CHUNK_TIMEOUT
                    ),
                )
            )
            output._gen.generate_type = GenerateType.ASYNC
        except RuntimeError as e:
            # Most likely cause is running this function without an event loop present
            raise e

        return output

    async def processing(
        self,
        mot: ModelOutputThunk,
        chunk: litellm.ModelResponse | litellm.ModelResponseStream,  # type: ignore
    ):
        """Accumulate content and thinking tokens from a single LiteLLM response chunk.

        Called during generation for each `ModelResponse` (non-streaming) or
        `ModelResponseStream` chunk (streaming). Tool call parsing is deferred to
        `post_processing`.

        Args:
            mot (ModelOutputThunk): The output thunk being populated.
            chunk (litellm.ModelResponse | litellm.ModelResponseStream): A single
                response object or streaming chunk from LiteLLM.
        """
        if mot.thinking is None:
            mot.thinking = ""
        if mot._underlying_value is None:
            mot._underlying_value = ""

        if isinstance(chunk, litellm.ModelResponse):  # type: ignore
            # choice should always be a `Choice`. There's some type weirdness going
            # on with how litellm have defined the `.choices` list.
            choice = chunk.choices[0]
            assert isinstance(choice, litellm.Choices)

            message = choice.message

            # vLLM exposes the reasoning trace under "reasoning" (not "reasoning_content").
            # Some OpenAI-compatible servers (e.g. vLLM, SGLang) use this key; older LiteLLM
            # versions do not remap it. Use is-None guard so an empty-string chunk isn't lost.
            thinking_chunk = message.get("reasoning_content")
            if thinking_chunk is None:
                thinking_chunk = message.get("reasoning")
            if thinking_chunk is not None:
                mot.thinking += thinking_chunk

            content_chunk = message.content
            if content_chunk is not None:
                mot._underlying_value += content_chunk

            if getattr(choice, "logprobs", None) is not None:
                mot._meta["logprobs"] = choice.logprobs

            # In some cases (converse API) Bedrock returns logprobs via additionalModelResponseFields.
            additional_fields = getattr(chunk, "model_extra", {}) or {}
            if "additionalModelResponseFields" in additional_fields:
                mot._meta["additionalModelResponseFields"] = additional_fields[
                    "additionalModelResponseFields"
                ]

            # Store the full response (includes usage) as a dict.
            mot.raw.response = chunk.model_dump()

        elif isinstance(chunk, litellm.ModelResponseStream):  # type: ignore
            message_delta = chunk.choices[0].delta

            # Same dual-key probe for streaming deltas.
            thinking_chunk = message_delta.get("reasoning_content")
            if thinking_chunk is None:
                thinking_chunk = message_delta.get("reasoning")
            if thinking_chunk is not None:
                mot.thinking += thinking_chunk

            content_chunk = message_delta.content
            if content_chunk is not None:
                mot._underlying_value += content_chunk

            stream_logprobs = getattr(chunk.choices[0], "logprobs", None)
            if stream_logprobs is not None:
                if "logprobs" not in mot._meta:
                    mot._meta["logprobs"] = []
                mot._meta["logprobs"].append(stream_logprobs)

            if mot.raw.streamed_chunks is None:
                mot.raw.streamed_chunks = []
            mot.raw.streamed_chunks.append(chunk.choices[0].model_dump())

            # Usage arrives on its own chunk (typically the last); record it now.
            if hasattr(chunk, "usage") and chunk.usage is not None:
                mot.generation.usage = chunk.usage.model_dump()

    async def post_processing(
        self,
        mot: ModelOutputThunk,
        conversation: list[dict],
        tools: dict[str, AbstractMelleaTool],
        thinking,
        _format,
    ):
        """Finalize the model output thunk after LiteLLM generation completes.

        Reconstructs a merged chat response from streaming chunks if applicable,
        extracts tool call requests, records token usage metrics, emits telemetry,
        and attaches the generate log to the output thunk.

        Args:
            mot (ModelOutputThunk): The output thunk to finalize.
            conversation (list[dict]): The chat conversation sent to the model,
                used for logging.
            tools (dict[str, AbstractMelleaTool]): Available tools, keyed by name.
            thinking: The thinking/reasoning effort level passed to the model, or
                `None` if reasoning mode was not enabled.
            _format: The structured output format class used during generation, if any.
        """
        # Reconstruct the top-level response from chunks if streamed.
        if mot.raw.streamed_chunks is not None:
            # Must handle ollama differently due to: https://github.com/BerriAI/litellm/issues/14579.
            # Check that we are targeting ollama with the model_id prefix litellm uses.
            separate_tools = "ollama" in self._model_id.split("/")[0]
            merged = chat_completion_delta_merge(
                mot.raw.streamed_chunks, force_all_tool_calls_separate=separate_tools
            )
            mot.raw.response = {"choices": [merged], "usage": mot.generation.usage}

        assert mot._call.action is not None, (
            "ModelOutputThunks should have their action assigned during generation"
        )
        assert mot._call.model_options is not None, (
            "ModelOutputThunks should have their model_opts assigned during generation"
        )

        # OpenAI-like streamed responses potentially give you chunks of tool calls.
        # As a result, we have to store data between calls and only then
        # check for complete tool calls in the post_processing step.
        response = mot.raw.response
        assert response is not None
        choice_response = response["choices"][0]
        tool_chunk = extract_model_tool_requests(tools, choice_response)
        if tool_chunk is not None:
            if mot.tool_calls is None:
                mot.tool_calls = []
            # Extend the tool_chunk list.
            mot.tool_calls.extend(tool_chunk)

        # Generate the log for this ModelOutputThunk.
        generate_log = GenerateLog()
        generate_log.prompt = conversation
        generate_log.backend = f"litellm::{self.model_id!s}"
        generate_log.model_options = mot._call.model_options
        generate_log.date = datetime.datetime.now()
        generate_log.model_output = response
        generate_log.extra = {
            "format": _format,
            "tools_available": tools,
            "tools_called": mot.tool_calls,
            "thinking": thinking,
        }
        generate_log.action = mot._call.action
        generate_log.result = mot

        mot._generate_log = generate_log

        # Non-streaming carries usage on the response; streaming already set it.
        if usage := response.get("usage"):
            mot.generation.usage = usage

        # Populate model and provider metadata
        mot.generation.model = self._model_id
        mot.generation.provider = self._provider
        mot.raw.provider = self._provider

        # Populate response-side metadata for telemetry
        if isinstance(response, dict):
            populate_response_metadata_openai_shape(mot, response)

    @staticmethod
    def _extract_tools(
        action, _format, model_opts, tool_calls, ctx
    ) -> dict[str, AbstractMelleaTool]:
        tools: dict[str, AbstractMelleaTool] = dict()
        if tool_calls:
            if _format:
                MelleaLogger.get_logger().warning(
                    f"Tool calling typically uses constrained generation, but you have specified a `format` in your generate call. NB: tool calling is superseded by format; we will NOT call tools for your request: {action}"
                )
            else:
                add_tools_from_model_options(tools, model_opts)
                add_tools_from_context_actions(tools, ctx.actions_for_available_tools())

                # Add the tools from the action for this generation last so that
                # they overwrite conflicting names.
                add_tools_from_context_actions(tools, [action])
            MelleaLogger.get_logger().info(f"Tools for call: {tools.keys()}")
        return tools

    async def _raw_uses_structured_outputs(self, api_base: str | None) -> bool:
        """Return whether `api_base` is a vLLM server that reads `structured_outputs`.

        Probes the server's `/version` endpoint once per `api_base` and caches the
        result. Without an explicit `api_base` there is no server to probe.

        Args:
            api_base: The endpoint the raw completion request will be sent to.

        Returns:
            True for vLLM >= 0.12, False otherwise.
        """
        if api_base is None:
            return False
        if api_base not in self._raw_structured_outputs:
            self._raw_structured_outputs[api_base] = await asyncio.to_thread(
                is_vllm_server_with_structured_output, api_base, {}
            )
        return self._raw_structured_outputs[api_base]

    async def _generate_from_raw(
        self,
        actions: Sequence[Component[C] | CBlock],
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[list[ModelOutputThunk], dict[str, Any] | None]:
        """Generate completions for multiple actions without chat templating via LiteLLM.

        Passes formatted prompt strings directly to LiteLLM's text completion endpoint.
        Tool calling is not supported on this endpoint. Per-MOT `mot.generation.usage`
        stays `None` because LiteLLM's text completion API only reports whole-batch usage.

        Args:
            actions (Sequence[Component[C] | CBlock]): Actions to generate completions for.
            ctx (Context): The current generation context.
            format (type[BaseModelSubclass] | None): Optional Pydantic model for
                structured output; sent as `structured_outputs` to vLLM >= 0.12
                and as `guided_json` otherwise.
            model_options (dict | None): Per-call model options.
            tool_calls (bool): Ignored; tool calling is not supported on this endpoint.

        Returns:
            tuple[list[ModelOutputThunk], dict | None]: `(results, usage)` where
                `results` is a list of model output thunks, one per action, and
                `usage` is the whole-batch token-usage dict or `None`.
        """
        await self.do_generate_walks(list(actions))
        if tool_calls:
            MelleaLogger.get_logger().warning(
                "The completion endpoint does not support tool calling."
            )

        # We don't do anything fancy for model_opts with generate from raw; litellm has too many potential options depending on provider.
        model_opts = self._simplify_and_merge(model_options)
        model_specific_options = self._make_backend_specific_and_remove(model_opts)
        # The text completion API takes `max_tokens`; `max_completion_tokens` is
        # chat-only and fails or is dropped here, depending on the provider.
        if "max_completion_tokens" in model_specific_options:
            model_specific_options["max_tokens"] = model_specific_options.pop(
                "max_completion_tokens"
            )

        if self._has_potential_event_loop_errors():
            MelleaLogger.get_logger().warning(
                "There is a known bug with litellm. This generation call may fail. If it does, you should ensure that you are either running only synchronous Mellea functions or running async Mellea functions from one asyncio.run() call."
            )

        prompts = [self.formatter.print(action) for action in actions]

        api_base = model_specific_options.pop("api_base", None) or (
            self._base_url if self._explicit_base_url else None
        )

        # Same precedence as the chat path: construction default < schema < caller.
        extra_body = ModelOption.merge_extra_body({}, self._default_extra_body)
        if format is not None:
            MelleaLogger.get_logger().warning(
                "The official OpenAI completion api does not accept response format / structured decoding; "
                "it will be passed as an extra arg."
            )
            # vLLM >= 0.12 reads `structured_outputs`; older vLLM reads `guided_json`.
            schema = format.model_json_schema()  # type: ignore
            if await self._raw_uses_structured_outputs(api_base):
                extra_body["structured_outputs"] = {"json": schema}
            else:
                extra_body["guided_json"] = schema

        user_extra_body = model_specific_options.pop("extra_body", None)
        if user_extra_body is not None:
            extra_body = ModelOption.merge_extra_body(extra_body, user_extra_body)
        if extra_body:
            model_specific_options["extra_body"] = extra_body

        completion_response = await litellm.atext_completion(
            model=self._model_id,
            prompt=prompts,
            api_base=api_base,
            **model_specific_options,
        )

        # Necessary for type checker.
        assert isinstance(completion_response, litellm.TextCompletionResponse)  # type: ignore

        usage_dump = (
            completion_response.usage.model_dump()
            if completion_response.usage
            else None
        )

        results = []
        date = datetime.datetime.now()
        responses = completion_response.choices
        if len(responses) != len(prompts):
            MelleaLogger.get_logger().error(
                "litellm appears to have sent your batch request as a single message; this typically happens with providers like ollama that don't support batching"
            )

        for res, action, prompt in zip(responses, actions, prompts):
            output = ModelOutputThunk(res.text)  # type: ignore
            # There is no context for generate_from_raw for now
            output._call.context = None
            output._call.action = action
            output._call.model_options = model_opts
            output.raw = RawProviderResponse(
                provider=self._provider, response=res.model_dump()
            )
            output.generation.model = self._model_id
            output.generation.provider = self._provider

            output.parsed_repr = (
                action.parse(output) if isinstance(action, Component) else output.value
            )

            generate_log = GenerateLog()
            generate_log.prompt = prompt
            generate_log.backend = f"litellm::{self.model_id!s}"
            generate_log.model_options = model_opts
            generate_log.date = date
            generate_log.model_output = completion_response
            generate_log.extra = {"seed": model_opts.get("seed", None)}
            generate_log.action = action
            output._generate_log = generate_log

            results.append(output)

        return results, usage_dump

    def _has_potential_event_loop_errors(self) -> bool:
        """In some cases litellm doesn't create a new async client. There doesn't appear to be any way for us to force that behavior. As a result, log a warning for known cases.

        This whole function can be removed once the bug is fixed: https://github.com/BerriAI/litellm/issues/15294.
        """
        # Async clients are tied to event loops.
        key = id(get_current_event_loop())

        has_potential_issue = False
        if (
            len(self._past_event_loops) > 0
            and key not in self._past_event_loops
            and "watsonx/" in str(self.model_id)
        ):
            has_potential_issue = True

        # Add this loop to the known set.
        self._past_event_loops.add(key)

        return has_potential_issue
