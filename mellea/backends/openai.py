# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A generic OpenAI compatible backend that wraps around the openai python sdk."""

import asyncio
import contextlib
import datetime
import functools
import inspect
import os
import threading
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from typing import Any

import openai
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.completion import Completion
from packaging.version import Version

from mellea.stdlib.requirements.requirement import ALoraRequirement

from ..backends import ModelIdentifier, model_ids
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
    RawProviderResponse,
    RenderedRequest,
    Requirement,
    Span,
)
from ..core.base import AbstractMelleaTool
from ..formatters import ChatFormatter, TemplateFormatter, granite as granite_formatters
from ..formatters.granite import intrinsics as intrinsics
from ..formatters.granite.intrinsics.util import json_field as _json_field
from ..helpers import (
    DEFAULT_CHUNK_TIMEOUT,
    ClientCache,
    _server_type,
    _ServerType,
    chat_completion_delta_merge,
    extract_model_tool_requests,
    get_current_event_loop,
    has_user_content,
    is_vllm_server_with_structured_output,
    message_to_openai_message,
    messages_to_docs,
    prefetch_audio_urls,
    send_to_queue,
    should_replay_reasoning,
    vllm_server_version,
    vllm_tokenize_single_tokens,
)
from ..stdlib.components import Intrinsic, Message
from ..stdlib.requirements import LLMaJRequirement
from ..telemetry.context import generate_request_id, with_context
from ._options import resolve_model_options
from .adapters import EmbeddedActivationRequest, EmbeddedBinding, Identity
from .adapters._core import (
    Adapter as _AdapterCore,
    PromptBinding,
    WeightsBinding,
    _afire_invocation_complete,
    _await_generation_reporting_error,
)
from .adapters.adapter import (
    AdapterInput,
    AdapterMixin,
    _composed_adapter_key,
    _dedupe_embedded_adapters,
    _discover_embedded_adapters,
    _obtain_prompt_io_yaml_config,
    validate_prompt_config,
)
from .backend import FormatterBackend
from .model_options import ModelOption
from .tools import (
    add_tools_from_context_actions,
    add_tools_from_model_options,
    convert_tools_to_json,
)
from .utils import populate_response_metadata_openai_shape

openai_ollama_batching_error = "json: cannot unmarshal array into Go struct field CompletionRequest.prompt of type string"

format: None = None  # typing this variable in order to shadow the global format function and ensure mypy checks for errors


_VLLM_MIN_LOGPROB_TOKEN_IDS_VERSION = Version("0.30.0")
"""Oldest vLLM on which `logprob_token_ids` was verified on chat completions."""

_VLLM_MAX_LOGPROB_TOKEN_IDS = 128
"""vLLM rejects a `logprob_token_ids` list longer than this."""


@dataclass
class _IntrinsicRender:
    """An intrinsic call rendered: the request, and what generating it needs."""

    request: RenderedRequest
    rewriter: Any  # granite_formatters.IntrinsicsRewriter
    rewritten: Any  # granite_formatters.ChatCompletion
    conversation: list[dict]
    tools: dict[str, AbstractMelleaTool]


@dataclass
class _ChatRender:
    """A chat call rendered: the request, and what generating it needs."""

    request: RenderedRequest
    conversation: list[dict]
    tools: dict[str, AbstractMelleaTool]
    response_format: dict[str, Any] | None


class OpenAIBackend(FormatterBackend, AdapterMixin):
    """A generic OpenAI compatible backend.

    Args:
        model_id (str | ModelIdentifier): OpenAI-compatible model identifier.
            Defaults to `model_ids.OPENAI_GPT_5_1`.
        formatter (ChatFormatter | None): Formatter for rendering components.
            Defaults to a `TemplateFormatter`. Only `LocalHFBackend` supports
            LLMON, so an `LLMONFormatter` or a registered LLMON model raises
            `ValueError`.
        base_url (str | None): Base URL for the API endpoint; defaults to the
            standard OpenAI endpoint if not set.
        model_options (dict | None): Default model options for generation requests.
        default_to_constraint_checking_alora (bool): If `False`, deactivates
            automatic rerouting of a plain `Requirement` to the
            `requirement-check` adapter; primarily for benchmarking and debugging.
        load_embedded_adapters (bool): If `True`, automatically registers
            embedded intrinsic adapters from *adapter_source* (or *model_id* if
            *adapter_source* is not set). Looks first for a local directory
            and then for a Hugging Face hub repo.
        adapter_source (str | None): Local directory path or Hugging Face hub
            repo ID from which to load embedded adapter configs. When `None`,
            falls back to *model_id*. Use this when the vLLM served model name
            differs from the adapter config location.
        adapter_revision (str): Git revision for embedded-adapter discovery
            from the Hugging Face Hub. Pin this to the same commit your
            server loaded to avoid a mid-flight Hub update silently
            changing the adapter configuration. Only used when
            *adapter_source* (or *model_id*) is a Hub repo ID; local
            directories are read as-is. Defaults to `"main"`.
        api_key (str | None): API key; falls back to `OPENAI_API_KEY` env var.
        default_extra_body (dict | None): Construction-time `extra_body` fields
            that are merged into every request this backend makes. Per-call
            `extra_body` values (from `model_options`) take precedence.
            `chat_template_kwargs` is deep-merged across all layers so that,
            for example, a construction-time `enable_thinking` flag is not
            silently dropped when the request also carries an `adapter_name`.
            Defaults to `{}` (no extra fields).
        kwargs: Additional keyword arguments forwarded to the OpenAI client.

    Attributes:
        to_mellea_model_opts_map_chats (dict): Mapping from chat-endpoint option names
            to Mellea `ModelOption` sentinel keys.
        from_mellea_model_opts_map_chats (dict): Mapping from Mellea sentinel keys to
            chat-endpoint option names.
        to_mellea_model_opts_map_completions (dict): Mapping from completions-endpoint
            option names to Mellea `ModelOption` sentinel keys.
        from_mellea_model_opts_map_completions (dict): Mapping from Mellea sentinel keys
            to completions-endpoint option names.

    Raises:
        TypeError: If `model_id` is neither a `str` nor a `ModelIdentifier` — most often
            `None`, from forwarding a `ModelIdentifier` field that this model does not set.
        ValueError: If `model_id` is an empty string, if neither `api_key` nor
            `OPENAI_API_KEY` is set, or if `model_id` is a `ModelIdentifier` with no `openai_name` set.
    """

    _supports_composed_adapters = True

    def __init__(
        self,
        model_id: str | ModelIdentifier = model_ids.OPENAI_GPT_5_1,
        formatter: ChatFormatter | None = None,
        base_url: str | None = None,
        model_options: dict | None = None,
        *,
        default_to_constraint_checking_alora: bool = True,
        load_embedded_adapters: bool = False,
        adapter_source: str | None = None,
        adapter_revision: str = "main",
        api_key: str | None = None,
        default_extra_body: dict | None = None,
        **kwargs,
    ):
        """Initialize an OpenAI-compatible backend with the given model ID and API credentials."""
        # Resolve the served model name first: an unusable model_id must fail here rather
        # than as a missing `self._model_id` at generation time. `None` reaches this branch
        # whenever a caller forwards a ModelIdentifier field that is unset for this model,
        # e.g. `SOME_MODEL.hf_model_name`.
        match model_id:
            case str():
                if not model_id.strip():
                    raise ValueError(
                        "model_id is an empty string. Pass the model name your endpoint "
                        "serves it under, or a ModelIdentifier from "
                        "`mellea.backends.model_ids`."
                    )
                self._model_id = model_id
            case ModelIdentifier():
                if model_id.openai_name is None:
                    raise ValueError(
                        "The ModelIdentifier passed as model_id has no `openai_name` set "
                        f"(hf_model_name={model_id.hf_model_name!r}), so there is no model name "
                        "to send to an OpenAI-compatible endpoint. Either use a ModelIdentifier "
                        "whose provider hosts the model, or pass the name your server serves the "
                        "model under as a string -- for self-hosted vLLM/SGLang that is usually "
                        "`hf_model_name` -- along with a matching `base_url`."
                    )
                self._model_id = model_id.openai_name
            case _:
                raise TypeError(
                    "model_id must be a str or ModelIdentifier, got "
                    f"{type(model_id).__name__}. ModelIdentifier fields such as "
                    "`hf_model_name` are `None` when the model has no name for that "
                    "provider; check the constant in `mellea.backends.model_ids`."
                )

        super().__init__(
            model_id=model_id,
            formatter=(
                formatter
                if formatter is not None
                else TemplateFormatter(model_id=model_id)
            ),
            model_options=model_options,
        )

        # A mapping of common options for this backend mapped to their Mellea ModelOptions equivalent.
        # These are usually values that must be extracted before hand or that are common among backend providers.
        # OpenAI has some deprecated parameters. Those map to the same mellea parameter, but
        # users should only be specifying a single one in their request.
        self.to_mellea_model_opts_map_chats = {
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
        # for the call to the model.
        self.from_mellea_model_opts_map_chats = {
            ModelOption.SEED: "seed",
            ModelOption.MAX_NEW_TOKENS: "max_completion_tokens",
            ModelOption.STREAM: "stream",
            ModelOption.STOP_SEQUENCES: "stop",
        }

        # See notes above.
        self.to_mellea_model_opts_map_completions = {
            "seed": ModelOption.SEED,
            "max_tokens": ModelOption.MAX_NEW_TOKENS,
            "stream": ModelOption.STREAM,
            "stop": ModelOption.STOP_SEQUENCES,
        }
        # See notes above.
        self.from_mellea_model_opts_map_completions = {
            ModelOption.SEED: "seed",
            ModelOption.MAX_NEW_TOKENS: "max_tokens",
            ModelOption.STREAM: "stream",
            ModelOption.STOP_SEQUENCES: "stop",
        }

        self.default_to_constraint_checking_alora = default_to_constraint_checking_alora
        self._default_extra_body: dict = default_extra_body or {}

        # Construction-time `extra_body` passed via the generic `model_options`
        # dict (as opposed to the dedicated `default_extra_body` param) must not
        # outrank a per-call `ModelOption.THINKING` the way `default_extra_body`
        # doesn't. Fold it into `_default_extra_body`'s tier now and exclude it
        # from `self.model_options` in `_simplify_and_merge`, so it can no longer
        # re-enter the per-call precedence chain as if it were caller-supplied
        # `extra_body` (#1617).
        construction_extra_body = self.model_options.get("extra_body")
        if isinstance(construction_extra_body, dict):
            self._default_extra_body = ModelOption.merge_extra_body(
                construction_extra_body, self._default_extra_body
            )

        self._provider: str = "openai"

        self._adapter_source = adapter_source
        self._adapter_revision = adapter_revision
        self._label_token_id_cache: dict[tuple[str, ...], list[int] | None] = {}

        # Use provided parameters or fall back to environment variables
        self._api_key = api_key
        # Resolve env here (not only in the SDK) so _server_type / init logging
        # see the same host the client will actually call.
        self._base_url = base_url or os.getenv("OPENAI_BASE_URL")

        # Validate that we have the required configuration
        if self._api_key is None and os.getenv("OPENAI_API_KEY") is None:
            raise ValueError(
                "OPENAI_API_KEY or api_key is required but not set. Please either:\n"
                "  1. Set the environment variable: export OPENAI_API_KEY='your-key-here'\n"
                "  2. Pass it as a parameter: OpenAIBackend(api_key='your-key-here')"
            )

        if self._base_url is None:
            MelleaLogger.get_logger().warning(
                "OPENAI_BASE_URL or base_url is not set.\n"
                "The openai SDK is going to assume that the base_url is `https://api.openai.com/v1`"
            )

        self._server_type: _ServerType = (
            _server_type(self._base_url)
            if self._base_url is not None
            else _ServerType.OPENAI
        )  # type: ignore
        if self._server_type != _ServerType.OPENAI:
            MelleaLogger.get_logger().info(
                "Mellea assumes you are NOT using the OpenAI platform, and that "
                "other model providers have less strict requirements on supporting "
                "JSON schemas passed into `format=`. If you encounter a server-side "
                "error when using format=, then you found an exception to this "
                "assumption. Please open an issue at "
                "github.com/generative-computing/mellea with the stack trace and "
                "your inference engine / model provider."
            )

        self._openai_client_kwargs = self.filter_openai_client_kwargs(**kwargs)

        self._client = openai.OpenAI(  # type: ignore
            api_key=self._api_key, base_url=self._base_url, **self._openai_client_kwargs
        )

        # Attempt to detect vllm so that we can pass the correct structured output payload based on vllm version.
        # This is only necessary when passing format to generate_from_raw.
        self._use_structured_output_for_raw = is_vllm_server_with_structured_output(
            base_url=str(self._client.base_url), headers=self._client._custom_headers
        )

        self._client_cache: ClientCache = ClientCache(
            2, aclose=lambda client: client.close()
        )

        self._added_adapters: dict[str, _AdapterCore] = {}
        # Raw io.yaml config for composed Adapter instances (Epic #929, issue
        # #1144), keyed by _composed_adapter_key(). A composed Adapter has no
        # `.config` field, so its io.yaml is cached here; see
        # _intrinsic_adapter_name_and_config.
        self._composed_adapter_configs: dict[str, dict] = {}
        self._adapter_lock = threading.RLock()
        # Backs _adapter_resolve_lock() — deliberately separate from
        # _adapter_lock (`_adapter_activation_lock()`); see that method's
        # docstring for the deadlock a shared lock would risk.
        self._adapter_resolve_lock_obj = threading.RLock()

        # Call once to create an async_client and populate the cache.
        _ = self._async_client

        # TODO: We should change this logic once we have a better protocol for "auto-loading"
        # adapters during call_intrinsic, or once we support other types of adapters for
        # OpenAIBackends.
        # OpenAI Backends only support embedded_adapters.
        self._uses_embedded_adapters = True
        if load_embedded_adapters:
            self.register_embedded_adapter_model(
                self._adapter_source or self._model_id, revision=self._adapter_revision
            )

    def __repr__(self) -> str:
        """Mask the API key to prevent accidental exposure in logs."""
        key_repr = "'***'" if self._api_key is not None else "None"
        return (
            f"{self.__class__.__name__}("
            f"model_id={self._model_id!r}, "
            f"base_url={self._base_url!r}, "
            f"_api_key={key_repr})"
        )

    def __str__(self) -> str:
        """Mask the API key to prevent accidental exposure in logs."""
        return repr(self)

    # ------------------------------------------------------------------
    # AdapterMixin implementation
    # ------------------------------------------------------------------

    def add_adapter(self, adapter: AdapterInput, *, config: dict | None = None) -> None:
        """Register an adapter with this backend.

        Accepts the full `AdapterInput` union to honour the mixin contract, but
        currently only a composed `Adapter` whose `weights` is an
        `EmbeddedBinding` (the Embedded/Granite Switch reality) or a
        `PromptBinding` (a weightless prompt fallback) is supported; other
        realities are rejected at runtime. As a side effect, an
        `EmbeddedBinding` weights handler is stamped with this backend's
        `base_model_name` in its `source` field. Refuses a name already
        registered instead of silently overwriting it.

        Args:
            adapter (AdapterInput): The adapter to register. Must be a composed
                `Adapter` whose `weights` is an `EmbeddedBinding` or a
                `PromptBinding`.
            config (dict | None): Raw io.yaml config for the composed `Adapter`.
                Required for an `EmbeddedBinding` (its config cannot be cheaply
                re-derived later); fetched from the catalog when omitted for a
                `PromptBinding`.

        Raises:
            TypeError: If `adapter` is not a supported Embedded or prompt
                adapter.
            ValueError: If `config` is not given for an `EmbeddedBinding` —
                registering the adapter without one would make it discoverable
                but permanently unable to generate.
            ValueError: If a prompt config has no usable `instruction`.
            ValueError: If a different adapter for the same name or capability
                is already registered.
        """
        if isinstance(adapter, _AdapterCore):
            if isinstance(adapter.weights, PromptBinding):
                binding = adapter.weights
                if config is None:
                    config = _obtain_prompt_io_yaml_config(binding)
                validate_prompt_config(
                    config,
                    name=binding.name,
                    source=f"on model slot {binding.target_model_name!r} "
                    f"in {binding.repo_id}",
                )
            elif not isinstance(adapter.weights, EmbeddedBinding):
                raise TypeError(
                    "OpenAIBackend only supports the Embedded/Granite Switch "
                    "reality or a prompt fallback for a composed Adapter; got "
                    f"{type(adapter.weights).__name__}."
                )
            # Validated ahead of the duplicate-registration guard below: a
            # malformed config= argument must raise even when the call would
            # otherwise be a silently-refused duplicate.
            if config is None:
                raise ValueError(
                    f"No io.yaml config given for composed embedded adapter "
                    f"{adapter.identity.name!r}; registering it without one "
                    "would leave it discoverable but unable to generate. "
                    "Pass config=, or register it via "
                    "register_embedded_adapter_model() or resolve_adapter()."
                )
            key = _composed_adapter_key(adapter)
            # Locked: a direct add_adapter() call (unlike resolve_adapter(),
            # which already holds this lock around its own add_adapter()
            # calls) is otherwise an unguarded check-then-write across
            # _added_adapters/_composed_adapter_configs — two concurrent
            # callers registering under the same key could each pass the
            # duplicate check below before either writes, then pair one
            # call's adapter with the other's config. Reentrant, so a caller
            # already holding it (resolve_adapter()) is unaffected.
            with self._adapter_activation_lock():
                if key in self._added_adapters:
                    MelleaLogger.get_logger().warning(
                        f"attempted to add adapter {key!r} but it is already "
                        "registered; refusing to overwrite it."
                    )
                    return
                self._check_one_adapter_per_capability(adapter)
                if isinstance(adapter.weights, EmbeddedBinding):
                    adapter.weights.source = self.base_model_name
                self._added_adapters[key] = adapter
                self._composed_adapter_configs[key] = config
            return

        raise TypeError(
            "OpenAIBackend currently only supports a composed Adapter whose "
            "weights is an EmbeddedBinding or a PromptBinding. "
            f"Got: {type(adapter).__name__}"
        )

    def list_adapters(self) -> list[str]:
        """Return qualified names of all registered adapters.

        Returns:
            list[str]: Qualified adapter names.
        """
        return list(self._added_adapters.keys())

    def remove_adapter(self, adapter_qualified_name: str) -> None:
        """Deregister an adapter, freeing its qualified name for reuse.

        Removes both the adapter and any cached configuration stored for a
        composed adapter. If the name is not registered, a log message is
        emitted and the method returns without error.

        Args:
            adapter_qualified_name (str): Qualified name of the adapter to
                deregister.
        """
        with self._adapter_activation_lock():
            adapter = self._added_adapters.pop(adapter_qualified_name, None)
            self._composed_adapter_configs.pop(adapter_qualified_name, None)

            if adapter is None:
                MelleaLogger.get_logger().info(
                    f"could not remove adapter {adapter_qualified_name} for backend "
                    f"{self}: adapter was not registered"
                )

    def _adapter_activation_lock(
        self,
    ) -> contextlib.AbstractContextManager[bool | None]:
        """Serialize `add_adapter()`'s registration-dict writes for this backend."""
        return self._adapter_lock

    def _adapter_resolve_lock(self) -> contextlib.AbstractContextManager[bool | None]:
        """A separate lock for `resolve_adapter()`/registration orchestration.

        Not `_adapter_lock` (the lock `_adapter_activation_lock()` returns):
        see that method's docstring, and the base class's
        `_adapter_resolve_lock()` docstring, for the deadlock a shared lock
        would risk.
        """
        return self._adapter_resolve_lock_obj

    # ------------------------------------------------------------------
    # Convenience registration helpers
    # ------------------------------------------------------------------

    def _intrinsic_adapter_name_and_config(
        self, adapter: "_AdapterCore"
    ) -> tuple[str, dict]:
        """Return the adapter-function name and raw io.yaml config for an adapter.

        A composed `Adapter` carries neither directly — `io_contract` does not
        yet drive `IntrinsicsRewriter`/`IntrinsicsResultProcessor` (Epic #929,
        issue #1144) — so its config is looked up from
        `_composed_adapter_configs`, cached at registration time (see
        `add_adapter`/`register_embedded_adapter_model`) since it comes from
        `adapter_index.json`/`io.yaml` and cannot be cheaply re-derived.

        Args:
            adapter: The adapter to resolve a name and config for.

        Returns:
            tuple[str, dict]: The adapter-function name and its parsed
            io.yaml config.

        Raises:
            ValueError: A composed adapter has no cached config (never
                registered via `add_adapter`/`register_embedded_adapter_model`).
        """
        key = _composed_adapter_key(adapter)
        config = self._composed_adapter_configs.get(key)
        if config is None:
            raise ValueError(
                f"No io.yaml config cached for composed adapter {key!r}; register "
                "it via register_embedded_adapter_model() or resolve_adapter()."
            )
        # Prompts can run on servers that reject `extra_body.documents`. "json" is
        # the only encoding with a standard role that the result processor decodes.
        if isinstance(adapter.weights, PromptBinding) and not config.get(
            "docs_as_message"
        ):
            config = {**config, "docs_as_message": "json"}
        return adapter.identity.name, config

    def register_embedded_adapter_model(
        self,
        source: str,
        *,
        revision: str = "main",
        cache_dir: str | None = None,
        intrinsic_name: str | None = None,
    ) -> list[str]:
        """Register embedded adapters from an Embedded Adapter model.

        Args:
            source (str): A local model directory path or Hugging Face Hub repo ID.
            revision (str): Git revision when loading from Hugging Face Hub.
            cache_dir (str | None): Cache directory for HF downloads.
            intrinsic_name (str | None): If provided, register only the adapter
                matching this adapter function name. `None` registers all
                adapters found in `source`.

        Returns:
            list[str]: Names of the registered intrinsics.

        Raises:
            ImportError: If Hugging Face Hub support is not installed.
            PermissionError: If the model repository is private or gated.
            FileNotFoundError: If the source has no adapter index.
            ValueError: If the source has no matching embedded adapter functions.
            ValueError: If `intrinsic_name` is given and a different adapter is
                already registered for its name or capability. Without
                `intrinsic_name`, such an adapter is skipped with a warning.
            TypeError: If an adapter from the source has an unsupported binding.
        """
        # Locked (unlike __init__'s call to this, which still runs
        # single-threaded during construction, before the backend is exposed
        # to any other thread): this method is now also the documented
        # post-construction way to load embedded adapters from a Hub repo or
        # model directory on a live backend, so a caller here can race another
        # thread's `add_adapter`/`resolve_adapter` — `add_adapter`'s
        # read-then-write across `_added_adapters` needs the same lock
        # `add_adapter` itself would take via `resolve_adapter`.
        # `_adapter_resolve_lock()`, not `_adapter_activation_lock()`: see the
        # lock-order note on the latter — this method's own I/O (this Hub
        # discovery call) must not run under the lock `add_adapter()` briefly
        # takes around its dict writes.
        with self._adapter_resolve_lock():
            discovered, skip_reasons = _discover_embedded_adapters(
                source,
                revision=revision,
                cache_dir=cache_dir,
                intrinsic_name=intrinsic_name,
            )
            if skip_reasons:
                self._adapter_skip_reasons = {
                    **self._adapter_skip_reasons,
                    **skip_reasons,
                }
            names = []
            # Under the activation lock across the whole loop: each conflict
            # check stays atomic with its add (no I/O here). Safe to hold
            # across add_adapter(), which takes only this lock.
            with self._adapter_activation_lock():
                for adapter, config in _dedupe_embedded_adapters(discovered):
                    # A bulk load skips an adapter whose capability is already
                    # registered; a request for one named adapter raises.
                    try:
                        self._check_one_adapter_per_capability(adapter)
                    except ValueError as e:
                        if intrinsic_name is not None:
                            raise
                        MelleaLogger.get_logger().warning(f"Skipping: {e}")
                        continue
                    key = _composed_adapter_key(adapter)
                    # add_adapter() caches config atomically with registration now, so
                    # a refused duplicate (a different object already holding `key`)
                    # never reaches that write — no separate clobber guard needed for
                    # the config. The identity check below is still required, though:
                    # add_adapter() returns None on both success and silent refusal,
                    # so this is the only way to know whether *this* adapter is the
                    # one that actually ended up registered, for the `names` result.
                    self.add_adapter(adapter, config=config)
                    if self._added_adapters.get(key) is adapter:
                        names.append(adapter.identity.name)
            return names

    @property
    def _async_client(self) -> openai.AsyncOpenAI:
        """OpenAI's client usually handles changing event loops but explicitly handle it here for edge cases.

        Raises:
            RuntimeError: If `close` or `aclose` has already closed this backend.
        """
        # Every generation path reaches its client through here, so this is where reuse
        # after close() has to stop. Without the guard the SDK's own failure mode is
        # worse than useless: a closed sync client surfaces as `APIConnectionError`,
        # indistinguishable from the server being down, and an async call rebuilds a
        # client into the emptied cache that then holds its sockets for the life of the
        # process.
        self._raise_if_closed()
        # get_or_create, not get/put: sync callers all key on None, so two threads
        # calling in would otherwise each build a client and leak one of them.
        return self._client_cache.get_or_create(
            get_current_event_loop(),
            lambda: openai.AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                **self._openai_client_kwargs,
            ),
        )

    def close(self) -> None:
        """Close the sync and cached async OpenAI clients, releasing their connections.

        Safe to call more than once; subsequent calls close nothing further.

        Teardown only, not a reset: the backend is marked closed, and generating with
        it afterwards raises `RuntimeError` instead of reopening a client. Build a new
        backend to keep generating.
        """
        # Marked closed before anything is closed: the flag is what stops a concurrent
        # caller from rebuilding a client into the cache `clear()` is about to empty.
        self._closed = True
        try:
            self._client.close()
        except Exception as e:
            MelleaLogger.get_logger().debug(f"Failed to close OpenAI client: {e}")
        self._client_cache.clear()

    async def aclose(self) -> None:
        """Async counterpart to `close`.

        Safe to call more than once; subsequent calls close nothing further. Leaves
        the backend closed to reuse on the same terms as `close`.
        """
        self._closed = True
        try:
            self._client.close()
        except Exception as e:
            MelleaLogger.get_logger().debug(f"Failed to close OpenAI client: {e}")
        await self._client_cache.aclear()

    @staticmethod
    def filter_openai_client_kwargs(**kwargs) -> dict:
        """Filter kwargs to only include valid OpenAI client constructor parameters.

        Args:
            kwargs: Arbitrary keyword arguments to filter.

        Returns:
            dict: A dict containing only keys accepted by `openai.OpenAI.__init__`.
        """
        openai_params = set(inspect.signature(openai.OpenAI.__init__).parameters.keys())  # type: ignore
        openai_params.discard("self")  # Remove 'self' parameter
        return {k: v for k, v in kwargs.items() if k in openai_params}

    def filter_chat_completions_kwargs(self, model_options: dict) -> dict:
        """Filter model options to only include valid OpenAI chat completions parameters.

        See https://platform.openai.com/docs/api-reference/chat/create for the full
        list of accepted parameters.

        Args:
            model_options (dict): Model options dict that may contain non-chat keys.

        Returns:
            dict: A dict containing only keys accepted by `chat.completions.create`.
        """
        from openai.resources.chat.completions import Completions

        chat_params = set(inspect.signature(Completions.create).parameters.keys())
        chat_params.discard("self")
        return {k: v for k, v in model_options.items() if k in chat_params}

    def filter_completions_kwargs(self, model_options: dict) -> dict:
        """Filter model options to only include valid OpenAI completions parameters.

        See https://platform.openai.com/docs/api-reference/completions for the full
        list of accepted parameters.

        Args:
            model_options (dict): Model options dict that may contain non-completions keys.

        Returns:
            dict: A dict containing only keys accepted by `completions.create`.
        """
        from openai.resources.completions import Completions

        completions_params = set(
            inspect.signature(Completions.create).parameters.keys()
        )
        completions_params.discard("self")  # Remove 'self' parameter
        return {k: v for k, v in model_options.items() if k in completions_params}

    def _simplify_and_merge(
        self, model_options: dict[str, Any] | None, is_chat_context: bool
    ) -> dict[str, Any]:
        """Simplifies model_options to use the Mellea specific ModelOption.Option and merges the backend's model_options with those passed into this call.

        Rules:
        - Within a model_options dict, existing keys take precedence. This means remapping to mellea specific keys will maintain the value of the mellea specific key if one already exists.
        - When merging, the keys/values from the dictionary passed into this function take precedence.

        Because this function simplifies and then merges, non-Mellea keys from the passed in model_options will replace
        Mellea specific keys from the backend's model_options.

        Args:
            model_options: the model_options for this call
            is_chat_context: set to True if using chat completion api

        Returns:
            a new dict

        Raises:
            ValueError: If `model_options` attempts to select a model. An
                OpenAIBackend's model is fixed when the backend is constructed.
        """
        remap_dict = self.to_mellea_model_opts_map_chats
        if not is_chat_context:
            remap_dict = self.to_mellea_model_opts_map_completions

        resolved_options = resolve_model_options(
            # `extra_body` is excluded here: it was already folded into
            # `_default_extra_body` at construction time (see `__init__`), so
            # merging it again would let it re-enter the per-call precedence
            # chain and outrank a per-call `ModelOption.THINKING`.
            backend_defaults={
                k: v for k, v in self.model_options.items() if k != "extra_body"
            },
            remap=remap_dict,
            call_options=model_options,
        )
        if "model" in resolved_options:
            raise ValueError(
                "model cannot be set via model_options on OpenAIBackend — model "
                "selection happens at the backend/session level (construct a backend "
                "per model, or start a session against the chosen model_id)."
            )
        return resolved_options

    def _make_backend_specific_and_remove(
        self, model_options: dict[str, Any], is_chat_context: bool
    ) -> dict[str, Any]:
        """Maps specified Mellea specific keys to their backend specific version and removes any remaining Mellea keys.

        Args:
            model_options: the model_options for this call
            is_chat_context: set to True if using chat completion api

        Returns:
            a new dict
        """
        remap_dict = self.from_mellea_model_opts_map_chats
        if not is_chat_context:
            remap_dict = self.from_mellea_model_opts_map_completions

        backend_specific = ModelOption.replace_keys(model_options, remap_dict)

        for opt, field in (
            (ModelOption.LOGITS, "generation.logits"),
            (ModelOption.RAW_LOGITS, "generation.raw_logits"),
        ):
            if model_options.get(opt) and opt not in self._warned_about:
                self._warned_about.add(opt)
                MelleaLogger.get_logger().warning(
                    f"{opt!r} is not supported by the OpenAI backend; {field} will be None."
                )

        # OpenAI Backend has specific filtering functionality.
        if is_chat_context:
            model_opts = self.filter_chat_completions_kwargs(backend_specific)
        else:
            model_opts = self.filter_completions_kwargs(backend_specific)

        return model_opts

    def _map_thinking_option(
        self, thinking: Any, extra_body: dict[str, Any]
    ) -> dict[str, Any]:
        """Maps `ModelOption.THINKING` to the correct backend parameter(s).

        Two mechanisms, both set (when applicable) so the right server picks
        up whichever it understands:
          - `extra_body["chat_template_kwargs"]["enable_thinking"]`: vLLM/Qwen3
          - `reasoning_effort`: OpenAI/DeepSeek/Ollama (string level; True →
            "medium", False → "none")

        Ollama-served models (e.g. granite4.2) think by default unless
        `reasoning_effort="none"` is sent (Ollama >= 0.33.1); real OpenAI
        rejects `"none"`, so that value is scoped to non-OpenAI servers.

        Args:
            thinking: the raw `ModelOption.THINKING` value (bool, string
                reasoning-effort level, or None).
            extra_body: the in-progress `extra_body` dict for this request;
                mutated in place to add `chat_template_kwargs` if `thinking`
                is a bool.

        Returns:
            dict[str, Any]: `reasoning_effort` params to merge into the
            request's top-level kwargs, or `{}` if `thinking` is None.
        """
        reasoning_params: dict[str, Any] = {}
        if thinking is None:  # False is a valid value — cannot use `if thinking`
            return reasoning_params
        if type(thinking) is bool:
            ctk = extra_body.get("chat_template_kwargs", {}) or {}
            ctk["enable_thinking"] = thinking
            extra_body["chat_template_kwargs"] = ctk
            if thinking:
                reasoning_params["reasoning_effort"] = "medium"
            elif self._server_type != _ServerType.OPENAI:
                reasoning_params["reasoning_effort"] = "none"
        elif thinking != "none" or self._server_type != _ServerType.OPENAI:
            reasoning_params["reasoning_effort"] = thinking
        return reasoning_params

    def _merge_user_extra_body(
        self, base: dict[str, Any], user: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Merges default_extra_body, Mellea-assembled extra_body, and caller-supplied extra_body.

        Merge order (lowest → highest priority):
          1. `self._default_extra_body` — set at construction time
          2. `base` — assembled by Mellea for this request (documents, structured_outputs, …)
          3. `user` — from the caller's per-call `model_options`

        Both must end up in a single `extra_body` value; passing two spreads
        that each contain one raises `TypeError` at call time.

        `chat_template_kwargs` is the only nested dict Mellea writes into
        `extra_body` and is deep-merged across all three layers so that, for
        example, a construction-time `{"enable_thinking": True}` is not silently
        dropped when a per-call `{"adapter_name": "foo"}` is also present.

        Args:
            base: the `extra_body` Mellea assembled for this request.
            user: `extra_body` taken from the caller's model_options, or None.

        Returns:
            a new dict; `base`, `user`, and `self._default_extra_body` are
            left unmodified.
        """
        # Delegate to the canonical helper — work on copies throughout so no
        # caller dict is mutated.  Two chained calls encode the three-tier order:
        #   1. construction defaults (lowest)  →  2. Mellea-assembled  →  3. caller (highest)
        merged = ModelOption.merge_extra_body(self._default_extra_body, base or {})
        if user is None:
            return merged
        return ModelOption.merge_extra_body(merged, user)

    async def _generate_from_context(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[ModelOutputThunk[C], Context]:
        """Generate a completion for `action` given `ctx` via the OpenAI chat API.

        Delegates to `generate_from_chat_context`. Only chat contexts are supported.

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
            ValueError: If `action` is an `ALoraRequirement` and its adapter is
                unavailable (not registered on this backend), or `ctx` renders no
                conversation, leaving the requirement-check adapter nothing to judge.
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
            await self.do_generate_walk(action)

            model_opts = self._simplify_and_merge(
                model_options, is_chat_context=ctx.is_chat_context
            )

            # Requirements can be automatically rerouted to a requirement adapter.
            if isinstance(action, Requirement):
                reroute_to_alora = self.default_to_constraint_checking_alora
                adapter_name = "requirement-check"

                if isinstance(action, ALoraRequirement):
                    reroute_to_alora = True
                    adapter_name = action.intrinsic_name
                    alora_action = action
                else:
                    assert action.description is not None, (
                        "must have a description when generating from a requirement"
                    )
                    alora_action = ALoraRequirement(action.description, adapter_name)

                if issubclass(type(action), LLMaJRequirement):
                    reroute_to_alora = False

                # An explicit ALoraRequirement runs whatever is registered under its
                # name; the automatic reroute runs only an aLoRA or a prompt.
                alora_req_adapter = (
                    self._find_requirement_adapter(
                        adapter_name, explicit=isinstance(action, ALoraRequirement)
                    )
                    if reroute_to_alora
                    else None
                )
                if alora_req_adapter is None and reroute_to_alora:
                    if isinstance(action, ALoraRequirement):
                        raise ValueError(
                            f"cannot validate an ALoraRequirement: backend {self} has "
                            f"no {adapter_name!r} adapter registered. Register one with "
                            "backend.add_adapter(), or use a plain Requirement."
                        )
                    reroute_to_alora = False

                # The requirement-check adapter judges the last assistant turn of the
                # conversation it is given, and this path never renders the requirement
                # template -- so unlike LLM-as-a-judge it has no inlined copy of the output
                # to fall back on. A context that renders nothing leaves it nothing to judge.
                adapter_view = ctx.view_for_generation() if reroute_to_alora else None
                if reroute_to_alora and not adapter_view:
                    # `None` means the history is non-linear and cannot be rendered at all;
                    # `[]` means it renders, but to nothing. Neither gives the adapter an
                    # assistant turn, so both are fatal here -- only the wording differs.
                    empty_view_reason = (
                        "its history is non-linear, so no conversation can be rendered"
                        if adapter_view is None
                        else "it renders no conversation"
                    )
                    if isinstance(action, ALoraRequirement):
                        raise ValueError(
                            f"cannot validate an ALoraRequirement over a "
                            f"{type(ctx).__name__}: {empty_view_reason}, so the "
                            f"{adapter_name} adapter has no assistant turn to judge. "
                            "Validate over a context that renders history (e.g. ChatContext), "
                            "or use a plain Requirement, which falls back to LLM-as-a-judge."
                        )
                    # Auto-rerouting a plain Requirement is an optimisation, not a request:
                    # fall back to LLM-as-a-judge, which inlines the output and still works.
                    warn_key = (
                        f"alora_reroute_empty_view_{type(ctx).__name__}"
                        f"_{adapter_view is None}"
                    )
                    if warn_key not in self._warned_about:
                        self._warned_about.add(warn_key)
                        MelleaLogger.get_logger().warning(
                            f"not rerouting requirements to the {adapter_name} adapter: "
                            f"{type(ctx).__name__} gives it nothing to judge -- "
                            f"{empty_view_reason}; using LLM-as-a-judge instead."
                        )
                    reroute_to_alora = False

                if reroute_to_alora:
                    mot = await self._generate_from_intrinsic(
                        alora_action,
                        ctx,
                        model_options=model_opts,
                        tool_calls=tool_calls,
                    )
                    return mot, ctx.add(alora_action).add(mot)

            elif isinstance(action, Intrinsic):
                mot = await self._generate_from_intrinsic(
                    action, ctx, model_options=model_opts, tool_calls=tool_calls
                )
                return mot, ctx.add(action).add(mot)

            result = await self.generate_from_chat_context(
                action,
                ctx,
                _format=format,
                model_options=model_options,
                tool_calls=tool_calls,
            )

        return result

    def _vllm_label_token_ids(self, labels: list[str]) -> list[int] | None:
        """Token ids of one-token decision labels, when the server can score them exactly.

        vLLM (0.30.0 and later, the version this was verified on) accepts
        `logprob_token_ids` and then returns the logprob of exactly those
        ids, so a label outside the top-K cannot be missed. The ids come
        from the server's own `/tokenize`. Anything else (another server,
        an older vLLM, a label that is not a single token, more labels than
        the server's 128-id cap) returns None and the caller keeps the
        top-K request. The result is cached per label set.

        Args:
            labels: The one-token label pool of the capability.

        Returns:
            The label token ids in label order, or None to use the top-K path.
        """
        key = (self._model_id if isinstance(self._model_id, str) else "", *labels)
        if key in self._label_token_id_cache:
            return self._label_token_id_cache[key]
        ids: list[int] | None = None
        base_url = str(self._client.base_url)
        headers = {**self._client.auth_headers, **self._client._custom_headers}
        version = vllm_server_version(base_url, headers)
        if (
            version is not None
            and version >= _VLLM_MIN_LOGPROB_TOKEN_IDS_VERSION
            and len(labels) <= _VLLM_MAX_LOGPROB_TOKEN_IDS
        ):
            try:
                ids = vllm_tokenize_single_tokens(
                    base_url,
                    headers,
                    self._model_id,
                    labels,  # type: ignore[arg-type]
                )
            except ValueError as exc:
                MelleaLogger.get_logger().info(
                    "Not requesting exact label logprobs from the server (%s); "
                    "using the top-K readout instead.",
                    exc,
                )
        self._label_token_id_cache[key] = ids
        return ids

    def _intrinsic_messages(self, ctx: Context) -> tuple[list[Span], list[Message]]:
        """The context's linearized spans and chat messages, for the intrinsic path.

        Raises:
            ValueError: If a message carries audio (intrinsics are evaluated
                over a text-only conversation).
        """
        linearized_context = ctx.view_for_generation()
        assert linearized_context is not None, (
            "If ctx.is_chat_context, then the context should be linearizable."
        )

        # NOTE: Explicitly do not add the action to the context here.
        #       Intrinsics modify the context through their rewriters.
        messages: list[Message] = self.formatter.to_chat_messages(linearized_context)

        # Intrinsics render through IntrinsicsRewriter, which validates the conversation
        # against a strict ChatCompletion whose message `content` must be a plain string
        # (or None on a tool-call-only assistant turn).
        # Any multimodal content list fails that with a dozen pydantic errors naming
        # message variants the caller never chose, so reject it here with something
        # actionable. Mirrors LocalHFBackend, which guards its intrinsic path the same way
        # (see `_check_no_multimodal_blocks`). Checked before the prefetch in
        # `_generate_from_intrinsic` so a URL block is not downloaded only to be rejected.
        if any(m.audio for m in messages):
            raise ValueError(
                "OpenAIBackend does not support audio on the intrinsic path: intrinsics "
                "are evaluated over a text-only conversation. Remove audio from the "
                "context before calling an intrinsic, or transcribe it and pass the "
                "transcript as text."
            )
        return linearized_context, messages

    def _render_intrinsic(
        self,
        action: Intrinsic,
        ctx: Context,
        messages: list[Message],
        *,
        adapter_name: str,
        intrinsic_config: dict,
        model_options: dict[str, Any],
        tool_calls: bool,
    ) -> "_IntrinsicRender":
        """Render an intrinsic call: the conversation, rewritten, and its tools.

        Shared by `render_request` and `_generate_from_intrinsic`, so what is
        recorded is what is sent. Taken after the intrinsic's rewriter.
        """
        rewriter = granite_formatters.IntrinsicsRewriter(
            config_dict=intrinsic_config, model_name=adapter_name
        )

        # Extract system prompt and prepend to conversation.
        system_prompt = model_options.get(ModelOption.SYSTEM_PROMPT, "")
        conversation: list[dict] = []
        if system_prompt != "":
            conversation.append({"role": "system", "content": system_prompt})
        # Intrinsic/adapter calls are single-shot evaluations over a rewritten
        # conversation, not multi-turn generation, so reasoning is never replayed
        # here (no `replay_reasoning=`) — unlike the chat path in
        # `_generate_from_context`, which applies `should_replay_reasoning`.
        conversation.extend(
            [message_to_openai_message(m, provider=self._provider) for m in messages]
        )

        docs = messages_to_docs(messages)

        # Convert our conversation into a proper chat completions dict.
        # `docs_as_message` would turn an empty list into an empty documents message.
        request_json: dict = {
            "messages": conversation,
            "extra_body": {"documents": docs} if docs else {},
        }

        rewritten = rewriter.transform(request_json, **action.intrinsic_kwargs)
        MelleaLogger.get_logger().debug(
            "Intrinsic '%s' rendered messages: %s",
            action.intrinsic_name,
            [m.content for m in rewritten.messages],
        )

        # Collect tools if tool_calls is enabled.
        tools: dict[str, AbstractMelleaTool] = dict()
        if tool_calls:
            add_tools_from_model_options(tools, model_options)
            add_tools_from_context_actions(tools, ctx.actions_for_available_tools())
            MelleaLogger.get_logger().info(f"Tools for call: {tools.keys()}")

        formatted_tools = convert_tools_to_json(tools)
        # An adapter function's io.yaml may declare the tools it was trained
        # with; a call that passes none is served with those.
        if not formatted_tools and intrinsic_config.get("tools"):
            formatted_tools = [dict(t) for t in intrinsic_config["tools"]]
        use_tools = len(formatted_tools) > 0

        # The rewriter may add instruction messages where 'role' is a default
        # (e.g. UserMessage with role="user").  exclude_unset would drop it,
        # so we always force 'role' into the serialized dict.
        messages_dicts = []
        for m in rewritten.messages:
            d = m.model_dump(exclude_unset=True)
            if "role" not in d:
                d["role"] = m.role
            messages_dicts.append(d)

        # --- tool_choice for the intrinsic path ----------------------------
        # An adapter function's io.yaml declares its `tool_choice`; without one
        # it is "none": no catalog adapter generates tool calls, they only need
        # the tool declarations in the prompt for context.  Without an explicit
        # tool_choice, vLLM defaults to "auto" and rejects the request unless
        # --enable-auto-tool-choice is set.
        intrinsic_tool_choice = intrinsic_config.get("tool_choice") or "none"

        tool_choice_value: str | None = intrinsic_tool_choice if use_tools else None

        labels = intrinsics.input._first_token_labels(
            intrinsic_config.get("transformations")
        )
        constraint: dict[str, Any] | None = None
        if labels is not None:
            constraint = {"labels": list(labels)}
        elif intrinsic_config.get("response_format") is not None:
            constraint = {
                "json_schema": _json_field(intrinsic_config["response_format"])
            }

        request = RenderedRequest(
            messages=messages_dicts,
            tools=formatted_tools if use_tools else None,
            tool_choice=tool_choice_value,
            constraint=constraint,
            adapter=adapter_name,
        )
        return _IntrinsicRender(request, rewriter, rewritten, conversation, tools)

    async def _generate_from_intrinsic(
        self,
        action: Intrinsic,
        ctx: Context,
        *,
        model_options: dict[str, Any],
        tool_calls: bool = False,
    ) -> ModelOutputThunk:
        """Generate a completion for an intrinsic via an embedded adapter or a prompt.

        Applies the intrinsic's I/O rewriter to transform the conversation,
        injects `intrinsic_name` into `chat_template_kwargs` so that the
        Granite Switch chat template activates the correct adapter, mirrors
        `documents` into `chat_template_kwargs` so servers without a
        first-class documents field still render them, sends the io.yaml
        schema as `response_format` as well as vLLM's `structured_outputs`
        so every server constrains decoding (a caller's `response_format`
        replaces the io.yaml schema in both fields), and post-processes the model
        output through the intrinsic's result processor.

        A prompt fallback skips the adapter activation and runs the base model
        as is, and sends `structured_outputs` only when the server is vLLM;
        `response_format` still carries the schema everywhere.

        Intrinsics default to options provided by `io.yaml`. Model options
        override these defaults. All model options besides streaming are
        respected.

        Args:
            action (Intrinsic): The intrinsic component to execute.
            ctx (Context): The current generation context (must be a chat context).
            model_options (dict[str, Any]): Merged model options for this call.
            tool_calls (bool): If `True`, expose available tools to the model
                and parse tool-call responses.

        Returns:
            ModelOutputThunk: A thunk that lazily resolves to the processed
            intrinsic output.

        Raises:
            NotImplementedError: If the context isn't a chat context, or if
                streaming is requested (intrinsic post-processing requires
                the complete response).
            ValueError: If no adapter is registered for the requested
                intrinsic, or a composed `Adapter` has no io.yaml config
                cached (see `_intrinsic_adapter_name_and_config`).
            TypeError: If the adapter is not a composed `Adapter`, or its
                `weights` isn't an `EmbeddedBinding` or a `PromptBinding`.
        """
        if not ctx.is_chat_context:
            raise NotImplementedError("Intrinsics require a chat context.")

        # Intrinsics don't support streaming because of their post-processing step.
        if model_options.get(ModelOption.STREAM, False):
            raise NotImplementedError(
                "Intrinsics do not support streaming due to structured output parsing."
            )

        # --- adapter lookup ------------------------------------------------
        adapter = self._find_adapter(action.intrinsic_name)
        if adapter is None:
            hint = "" if action.metadata.repo_id else " (no catalog entry)"
            raise ValueError(
                f"backend ({self}) has no adapter for processing adapter function: "
                f"{action.intrinsic_name}{hint}"
            )

        # TODO: OpenAIBackend only supports EmbeddedAdapters.
        #       It should be refactored into a specific adapter.transform() function.
        if not isinstance(adapter, _AdapterCore):
            raise TypeError(
                "OpenAIBackend only supports a composed Adapter, "
                f"got: {type(adapter).__name__}"
            )

        adapter_name, intrinsic_config = self._intrinsic_adapter_name_and_config(
            adapter
        )

        linearized_context, messages = self._intrinsic_messages(ctx)
        if intrinsic_config.get("docs_as_message") and not messages_to_docs(messages):
            intrinsic_config = {**intrinsic_config, "docs_as_message": None}

        result_processor = granite_formatters.IntrinsicsResultProcessor(
            config_dict=intrinsic_config
        )

        # Same off-thread resolution as the chat path below. The shared cache makes this
        # a hit whenever a prior generation touched the URL, but an intrinsic run against
        # a hand-built ChatContext (the documented pattern for the intrinsic helpers)
        # would otherwise download it inline and block the event loop.
        await prefetch_audio_urls(messages)

        render = self._render_intrinsic(
            action,
            ctx,
            messages,
            adapter_name=adapter_name,
            intrinsic_config=intrinsic_config,
            model_options=model_options,
            tool_calls=tool_calls,
        )
        rewriter, rewritten = render.rewriter, render.rewritten
        conversation, tools = render.conversation, render.tools
        formatted_tools = render.request.tools or []
        use_tools = len(formatted_tools) > 0

        # --- prepare extra_body and api_params --------------------------------
        extra_body = {}
        if rewritten.extra_body is not None:
            extra_body = rewritten.extra_body.model_dump(exclude_unset=True)

        # Start with rewriter parameters (io.yaml defaults).
        api_params: dict[str, Any] = {}
        if rewriter.parameters:
            api_params.update(rewriter.parameters)

        # Remap and filter remaining model options, then overlay onto api_params
        # so user values override rewriter/io.yaml defaults.
        user_api_params = self._make_backend_specific_and_remove(
            model_options, is_chat_context=True
        )
        user_extra_body = user_api_params.pop("extra_body", None)
        if user_extra_body is not None:
            protected_extra_body_keys = {
                "messages",
                "model",
                "parallel_tool_calls",
                "stream",
                "stream_options",
                "tool_choice",
                "tools",
            }
            overridden_keys = protected_extra_body_keys.intersection(user_extra_body)
            if overridden_keys:
                raise ValueError(
                    "extra_body cannot override intrinsic request fields: "
                    + ", ".join(sorted(overridden_keys))
                )
        api_params.update(user_api_params)

        thinking = model_options.get(ModelOption.THINKING)
        api_params.update(self._map_thinking_option(thinking, extra_body))

        extra_body = self._merge_user_extra_body(extra_body, user_extra_body)

        # One-token decisions: ask a vLLM server for the logprobs of exactly the
        # label token ids instead of scanning its top-K, so a label outside the
        # top-K cannot be missed. The server returns the requested ids as
        # decoded strings, which the first_token rule matches exactly as before.
        first_token_labels = intrinsics.input._first_token_labels(
            intrinsic_config.get("transformations")
        )
        if first_token_labels is not None:
            label_ids = await asyncio.to_thread(
                self._vllm_label_token_ids, first_token_labels
            )
            if label_ids is not None:
                extra_body["logprob_token_ids"] = label_ids

        # vLLM reads documents from its first-class request field, but other
        # OpenAI-compatible servers (llama-server is the tested one) drop
        # unknown top-level fields and only reach chat-template variables
        # through `chat_template_kwargs` — there, the Granite Switch
        # template's `documents` variable never renders and every RAG
        # adapter sees an empty document set. Mirror documents into
        # `chat_template_kwargs` so both server families render them; vLLM
        # folds both shapes into the same template context, so the duplicate
        # is harmless there. A caller's own `chat_template_kwargs.documents`
        # wins on llama-server. On vLLM, which copy wins depends on the
        # version (current `build_chat_params` merges the top-level field over
        # it; 0.11 and earlier let `chat_template_kwargs` win), so don't rely
        # on such an override there.
        documents = extra_body.get("documents")
        if documents:
            kwargs = dict(extra_body.get("chat_template_kwargs") or {})
            if "documents" not in kwargs:
                kwargs["documents"] = documents
                extra_body["chat_template_kwargs"] = kwargs

        # The same split applies to constrained decoding: the io.yaml schema
        # arrives as vLLM's own `structured_outputs` field, which llama-server
        # ignores, so adapters would decode unconstrained there. Also send it
        # as the OpenAI-standard `response_format`, which both servers honour;
        # vLLM folds it back into the same `structured_outputs.json`.
        #
        # A caller's own `response_format` wins on both servers. vLLM applies
        # `response_format` on top of `structured_outputs` rather than
        # replacing it, so a caller's `json_object` would collide with the
        # io.yaml `json` constraint and a caller's `text` would leave it in
        # force. Drop the io.yaml constraint unless the caller set
        # `structured_outputs` themselves. The caller's format can arrive as a
        # model option or inside `extra_body` (which the SDK merges over the
        # typed kwargs), so resolve it from both. A `None` value counts as
        # unset, so it cannot switch constraining off.
        caller_response_format = user_api_params.get("response_format")
        if caller_response_format is None:
            caller_response_format = extra_body.get("response_format")
        if caller_response_format is not None and not (
            user_extra_body and "structured_outputs" in user_extra_body
        ):
            extra_body.pop("structured_outputs", None)
        structured_outputs = extra_body.get("structured_outputs")
        schema = (
            structured_outputs.get("json")
            if isinstance(structured_outputs, dict)
            else None
        )
        if (
            isinstance(schema, dict)
            and api_params.get("response_format") is None
            and caller_response_format is None
        ):
            api_params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": action.intrinsic_name, "schema": schema},
            }

        # Embedded adapters activate via control tokens in the chat template;
        # the binding owns the final request edit so callers cannot override
        # the adapter selected for this intrinsic. A composed embedded Adapter
        # always carries an EmbeddedBinding, but guard against a mismatched
        # `.weights` (e.g. a wrongly-constructed adapter) so activation fails
        # loudly here rather than silently sending an unactivated request.
        # A prompt fallback runs the base model as is, so it edits no
        # activation fields.
        if isinstance(adapter.weights, PromptBinding):
            adapter.weights.activate()
            # The rewriter sets `model` to the adapter name; `model` is passed
            # to the client separately below.
            api_params.pop("model", None)
            # `structured_outputs` is vLLM's own field, and hosted endpoints
            # reject unknown fields; `response_format` above carries the
            # schema to every server.
            if not self._use_structured_output_for_raw:
                extra_body.pop("structured_outputs", None)
        elif isinstance(adapter.weights, EmbeddedBinding):
            activation_request = EmbeddedActivationRequest(
                extra_body=extra_body, api_params=api_params
            )
            await adapter.weights.apply_activation(activation_request, adapter.identity)
        else:
            raise TypeError(
                f"adapter weights must be an EmbeddedBinding or a PromptBinding; "
                f"got {type(adapter.weights).__name__}. Activation cannot proceed."
            )

        # --- call the OpenAI-compatible API --------------------------------
        messages_dicts = render.request.messages
        # `tool_choice` is sent only when the render sets one (tools are
        # declared): an explicit `null` next to structured outputs is rejected
        # by vLLM >= 0.23. A caller's own `ModelOption.TOOL_CHOICE` wins.
        if render.request.tool_choice is not None:
            api_params.setdefault("tool_choice", render.request.tool_choice)

        chat_response = _await_generation_reporting_error(
            self._async_client.chat.completions.create(
                model=self._model_id,
                messages=messages_dicts,  # type: ignore
                tools=formatted_tools if use_tools else None,  # type: ignore
                extra_body=extra_body,
                **api_params,
            ),
            adapter.identity,
            adapter.weights,
        )

        # --- wire up ModelOutputThunk with intrinsic post-processing ------
        output = ModelOutputThunk(None)
        output._gen.start = datetime.datetime.now()
        output._call.context = linearized_context
        output._call.action = action
        output._call.model_options = model_options

        async def granite_formatters_processing(
            mot: ModelOutputThunk,
            chunk: ChatCompletion,
            rewritten: granite_formatters.ChatCompletion,
            result_processor: granite_formatters.IntrinsicsResultProcessor,
            identity: Identity,
            weights: "WeightsBinding | EmbeddedBinding",
        ):
            """Accumulate content and apply intrinsic result processing."""
            import json as _json

            # Kept in one try, including the self.processing() call: a
            # response with an empty choices list raises IndexError there
            # (openai.py's processing() indexes chunk.choices[0].message
            # unguarded), and that must still fire outcome="error" rather
            # than skip the emit entirely.
            error: BaseException | None = None
            try:
                # Delegate standard metadata storage to the shared processing method.
                await self.processing(mot, chunk)

                response_dict = chunk.model_dump()
                res = result_processor.transform(response_dict, rewritten)
                # Kept inside the try: a malformed `res` (e.g. an empty
                # choices list) must still fire outcome="error", not success
                # then raise — the exact bug #1559 reverted.
                mot._underlying_value = res.choices[0].message.content
            except _json.JSONDecodeError as e:
                error = e
                raise ValueError(
                    f"Intrinsic did not return a JSON: "
                    f"{chunk.choices[0].message.content}"
                ) from e
            except BaseException as e:
                error = e
                raise
            finally:
                await _afire_invocation_complete(
                    identity=identity,
                    weights=weights,
                    outcome=(
                        "success"
                        if error is None
                        else "schema_error"
                        if isinstance(error, _json.JSONDecodeError)
                        else "error"
                    ),
                    error=error,
                )

        # Processing functions only pass the ModelOutputThunk (and current chunk
        # of response). Bind the other vars necessary for each processing step.
        output._gen.process = functools.partial(
            granite_formatters_processing,
            rewritten=rewritten,
            result_processor=result_processor,
            identity=adapter.identity,
            weights=adapter.weights,
        )

        output._gen.post_process = functools.partial(
            self.post_processing,
            tools=tools,
            conversation=conversation,
            thinking=thinking,
            seed=model_options.get(ModelOption.SEED, None),
            _format=None,
        )

        try:
            # To support lazy computation, will need to remove this create_task
            # and store just the unexecuted coroutine.
            # We can also support synchronous calls by adding a flag and changing
            # this ._gen.generate function.

            # This function should always be called from a running event loop so
            # we don't have to worry about scheduling the task to a specific
            # event loop here.
            output._gen.generate = asyncio.create_task(
                send_to_queue(
                    chat_response,
                    output,
                    chunk_timeout=model_options.get(
                        ModelOption.STREAM_TIMEOUT, DEFAULT_CHUNK_TIMEOUT
                    ),
                )
            )
            output._gen.generate_type = GenerateType.ASYNC
        except RuntimeError as e:
            # Most likely cause is running this function without an event loop present.
            raise e

        return output

    async def generate_from_chat_context(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        _format: type[BaseModelSubclass]
        | None = None,  # Type[BaseModelSubclass] is a class object of a subclass of BaseModel
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[ModelOutputThunk[C], Context]:
        """Generate a new completion from the provided Context using this backend's `Formatter`.

        Formats the context and action into OpenAI-compatible chat messages, submits the
        request asynchronously, and returns a thunk that lazily resolves the output.

        Args:
            action (Component[C] | CBlock): The component or content block to generate
                a completion for.
            ctx (Context): The current generation context.
            _format (type[BaseModelSubclass] | None): Optional Pydantic model class for
                structured output decoding.
            model_options (dict | None): Per-call model options.
            tool_calls (bool): If `True`, expose available tools and parse responses.

        Returns:
            tuple[ModelOutputThunk[C], Context]: A thunk holding the (lazy) model output
                and an updated context that includes `action` and the new output.

        Raises:
            ValueError: If no user-role message has non-whitespace text,
                images, audio, or documents.
        """
        await self.do_generate_walk(action)

        mot = await self._generate_from_chat_context_standard(
            action,
            ctx,
            _format=_format,
            model_options=model_options,
            tool_calls=tool_calls,
        )
        return mot, ctx.add(action).add(mot)

    def _render_chat(
        self,
        action: Span,
        ctx: Context,
        messages: list[Message],
        *,
        model_opts: dict[str, Any],
        _format: type[BaseModelSubclass] | None,
        tool_calls: bool,
    ) -> _ChatRender:
        """Render a chat call: its conversation, response format and tools.

        Shared by `render_request` and `_generate_from_chat_context_standard`,
        so what is recorded is what is sent. `messages` are the context's and
        the action's, as chat messages.
        """
        conversation: list[dict] = []
        system_prompt = model_opts.get(ModelOption.SYSTEM_PROMPT, "")
        if system_prompt != "":
            conversation.append({"role": "system", "content": system_prompt})
        replay_flags = should_replay_reasoning(messages, self._provider)
        conversation.extend(
            [
                message_to_openai_message(
                    m, self.formatter, replay_reasoning=replay, provider=self._provider
                )
                for m, replay in zip(messages, replay_flags)
            ]
        )

        response_format: dict[str, Any] | None = None
        if _format is not None:
            if self._server_type == _ServerType.OPENAI:
                # The OpenAI platform requires that additionalProperties=False on all response_format schemas.
                # However, not all schemas generates by Mellea include additionalProperties.
                # GenerativeStub, in particular, does not add this property.
                # The easiest way to address this disparity between OpenAI and other inference providers is to
                # monkey-patch the response format exactly when we are actually using the OpenAI server.
                #
                # This only addresses the additionalProperties=False constraint.
                # Other constraints we should be checking/patching are described here:
                # https://platform.openai.com/docs/guides/structured-outputs?api-mode=chat
                monkey_patched_response_schema = _format.model_json_schema()  # type: ignore
                monkey_patched_response_schema["additionalProperties"] = False
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": _format.__name__,
                        "schema": monkey_patched_response_schema,
                        "strict": True,
                    },
                }
            else:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": _format.__name__,
                        "schema": _format.model_json_schema(),  # type: ignore
                        "strict": True,
                    },
                }

        # Append tool call information if applicable.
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

        formatted_tools = convert_tools_to_json(tools)
        constraint = (
            None
            if response_format is None
            else {"json_schema": response_format["json_schema"]["schema"]}
        )
        request = RenderedRequest(
            messages=conversation, tools=formatted_tools or None, constraint=constraint
        )
        return _ChatRender(request, conversation, tools, response_format)

    def _chat_messages(
        self, action: Span, ctx: Context
    ) -> tuple[list[Span], list[Message]]:
        """The context's linearized spans, and its and the action's chat messages.

        Raises:
            ValueError: If no user-role message has non-whitespace text,
                images, audio, or documents.
        """
        linearized_context = ctx.view_for_generation()
        assert linearized_context is not None, (
            "Cannot generate from a non-linear context in a FormatterBackend."
        )
        # Convert our linearized context into a sequence of chat messages. Template formatters have a standard way of doing this.
        messages: list[Message] = self.formatter.to_chat_messages(linearized_context)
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
        return linearized_context, messages

    def render_request(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> RenderedRequest:
        """The request `generate_from_context` would send, without sending it.

        The same rendering the generate path uses: for an `Intrinsic`, taken
        after its rewriter. An `Intrinsic` with no adapter registered under its
        name renders with the `io_config` it declares (an adapter function not
        yet trained). Audio URLs in a chat context are fetched inline.

        Args:
            action: The component to generate from, passed separately from `ctx`.
            ctx: The rest of the context, excluding `action` (a chat context).
            format: A response format for structured outputs (chat path only).
            model_options: Per-call model options.
            tool_calls: Whether the call exposes tools to the model.

        Returns:
            The request, as the generate path would send it.

        Raises:
            NotImplementedError: For a non-chat context, or for a `Requirement`
                action (whose rerouting to a requirement adapter is the
                generate path's decision).
            ValueError: For an `Intrinsic` with no adapter registered and no
                `io_config`; or when the conversation is empty or, on the
                intrinsic path, carries audio.
            TypeError: If the registered adapter is not a composed `Adapter`.
        """
        if not ctx.is_chat_context:
            raise NotImplementedError("render_request needs a chat context.")
        if isinstance(action, Requirement):
            raise NotImplementedError(
                "render_request does not render a Requirement: rerouting it to "
                "a requirement adapter is decided when generating."
            )
        if isinstance(action, Intrinsic):
            model_opts = self._simplify_and_merge(model_options, is_chat_context=True)
            adapter = self._find_adapter(action.intrinsic_name)
            if adapter is None:
                if action.io_config is None:
                    raise ValueError(
                        f"backend ({self}) has no adapter for processing adapter "
                        f"function: {action.intrinsic_name}, and the call declares "
                        "no io_config to render it with"
                    )
                adapter_name, config = action.intrinsic_name, action.io_config
            else:
                if not isinstance(adapter, _AdapterCore):
                    raise TypeError(
                        "OpenAIBackend only supports a composed Adapter, "
                        f"got: {type(adapter).__name__}"
                    )
                adapter_name, config = self._intrinsic_adapter_name_and_config(adapter)
            _, messages = self._intrinsic_messages(ctx)
            return self._render_intrinsic(
                action,
                ctx,
                messages,
                adapter_name=adapter_name,
                intrinsic_config=config,
                model_options=model_opts,
                tool_calls=tool_calls,
            ).request
        model_opts = self._simplify_and_merge(model_options, is_chat_context=True)
        _, messages = self._chat_messages(action, ctx)
        return self._render_chat(
            action,
            ctx,
            messages,
            model_opts=model_opts,
            _format=format,
            tool_calls=tool_calls,
        ).request

    async def _generate_from_chat_context_standard(
        self,
        action: Span,
        ctx: Context,
        *,
        _format: type[BaseModelSubclass]
        | None = None,  # Type[BaseModelSubclass] is a class object of a subclass of BaseModel
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> ModelOutputThunk:
        model_opts = self._simplify_and_merge(
            model_options, is_chat_context=ctx.is_chat_context
        )
        linearized_context, messages = self._chat_messages(action, ctx)

        # Resolve any audio URLs off-thread so the sync serializer below hits the cache
        # instead of blocking the event loop on a download.
        await prefetch_audio_urls(messages)

        render = self._render_chat(
            action,
            ctx,
            messages,
            model_opts=model_opts,
            _format=_format,
            tool_calls=tool_calls,
        )
        conversation, tools = render.conversation, render.tools
        extra_params: dict[str, Any] = {}
        if render.response_format is not None:
            extra_params["response_format"] = render.response_format
        formatted_tools = render.request.tools or []
        use_tools = len(formatted_tools) > 0

        # NOTE: don't pass THINKING to non-reasoning models (e.g. gpt-4o).
        thinking = model_opts.get(ModelOption.THINKING)
        ctk_body: dict[str, Any] = extra_params.get("extra_body", {}) or {}
        reasoning_params = self._map_thinking_option(thinking, ctk_body)
        extra_params["extra_body"] = ctk_body

        # Request usage information in streaming responses
        if model_opts.get(ModelOption.STREAM, False):
            extra_params["stream_options"] = {"include_usage": True}

        # Build the final backend-specific params and merge any user-supplied
        # extra_body into extra_params so there is a single extra_body source.
        # Two spreads each containing extra_body raises TypeError at call time.
        backend_specific = self._make_backend_specific_and_remove(
            model_opts, is_chat_context=ctx.is_chat_context
        )
        user_extra_body = backend_specific.pop("extra_body", None)
        extra_params["extra_body"] = self._merge_user_extra_body(
            extra_params.get("extra_body") or {}, user_extra_body
        )

        chat_response: Coroutine[
            Any, Any, ChatCompletion | openai.AsyncStream[ChatCompletionChunk]
        ] = self._async_client.chat.completions.create(
            model=self._model_id,
            messages=conversation,  # type: ignore
            tools=formatted_tools if use_tools else None,  # type: ignore
            # parallel_tool_calls=False, # We only support calling one tool per turn. But we do the choosing on our side so we leave this False.
            **extra_params,
            **reasoning_params,  # type: ignore
            **backend_specific,
        )  # type: ignore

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
            tools=tools,
            conversation=conversation,
            thinking=thinking,
            seed=model_opts.get(ModelOption.SEED, None),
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
        self, mot: ModelOutputThunk, chunk: ChatCompletion | ChatCompletionChunk
    ):
        """Accumulate content from a single OpenAI response object into the output thunk.

        Called for each `ChatCompletion` (non-streaming) or `ChatCompletionChunk`
        (streaming). Tool call parsing is deferred to `post_processing`.

        Args:
            mot (ModelOutputThunk): The output thunk being populated.
            chunk (ChatCompletion | ChatCompletionChunk): A single response object or
                streaming delta from the OpenAI API.
        """
        if mot.thinking is None:
            mot.thinking = ""
        if mot._underlying_value is None:
            mot._underlying_value = ""

        if isinstance(chunk, ChatCompletion):
            message = chunk.choices[0].message

            # reasoning_content (Anthropic/DeepSeek attribute path) takes priority;
            # fall back to the "reasoning" extra field used by vLLM and compatible servers.
            thinking_chunk = getattr(message, "reasoning_content", None)
            if thinking_chunk is None:
                thinking_chunk = (message.model_extra or {}).get("reasoning")
            if thinking_chunk is not None:
                mot.thinking += thinking_chunk

            content_chunk = message.content
            if content_chunk is not None:
                mot._underlying_value += content_chunk

            # Store the full response (includes usage) as a dict.
            mot.raw.response = chunk.model_dump()

        elif isinstance(chunk, ChatCompletionChunk):
            # Usage arrives on its own chunk (typically the last); record it now.
            if hasattr(chunk, "usage") and chunk.usage is not None:
                mot.generation.usage = chunk.usage.model_dump()

            # Some chunks (like the final usage chunk) may not have choices
            if len(chunk.choices) == 0:
                return

            message_delta = chunk.choices[0].delta
            thinking_chunk = getattr(message_delta, "reasoning_content", None)
            if thinking_chunk is None:
                thinking_chunk = (message_delta.model_extra or {}).get("reasoning")
            if thinking_chunk is not None:
                mot.thinking += thinking_chunk

            content_chunk = message_delta.content
            if content_chunk is not None:
                mot._underlying_value += content_chunk

            if mot.raw.streamed_chunks is None:
                mot.raw.streamed_chunks = []
            mot.raw.streamed_chunks.append(chunk.choices[0].model_dump())

    async def post_processing(
        self,
        mot: ModelOutputThunk,
        tools: dict[str, AbstractMelleaTool],
        conversation: list[dict],
        thinking,
        seed,
        _format,
    ):
        """Finalize the output thunk after OpenAI generation completes.

        Reconstructs a merged chat response from streaming chunks if applicable,
        extracts any tool call requests, records token usage metrics, emits telemetry,
        and attaches the generate log.

        Args:
            mot (ModelOutputThunk): The output thunk to finalize.
            tools (dict[str, AbstractMelleaTool]): Available tools, keyed by name.
            conversation (list[dict]): The chat conversation sent to the model,
                used for logging.
            thinking: The reasoning value passed to the model: a string level
                (`"low"`, `"medium"`, `"high"`) for explicit effort strings,
                `True`/`False` for the bool toggle, or `None` if reasoning
                was not enabled.
            seed: The random seed used during generation, or `None`.
            _format: The structured output format class used during generation, if any.
        """
        # Reconstruct the top-level response from chunks if streamed.
        if mot.raw.streamed_chunks is not None:
            merged = chat_completion_delta_merge(mot.raw.streamed_chunks)
            mot.raw.response = {"choices": [merged], "usage": mot.generation.usage}

        assert mot._call.action is not None, (
            "ModelOutputThunks should have their action assigned during generation"
        )
        assert mot._call.model_options is not None, (
            "ModelOutputThunks should have their model_opts assigned during generation"
        )

        # OpenAI streamed responses give you chunks of tool calls.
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
        generate_log.backend = f"openai::{self.model_id!s}"
        generate_log.model_options = mot._call.model_options
        generate_log.date = datetime.datetime.now()
        # Store the full response (includes usage info)
        generate_log.model_output = response
        generate_log.extra = {
            "format": _format,
            "thinking": thinking,
            "tools_available": tools,
            "tools_called": mot.tool_calls,
            "seed": seed,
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

    async def _generate_from_raw(
        self,
        actions: Sequence[Component[C] | CBlock],
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[list[ModelOutputThunk], dict[str, Any] | None]:
        """Generate completions for multiple actions without chat templating via the OpenAI completions API.

        Passes formatted prompt strings directly to the completions endpoint.
        Tool calling is not supported on this endpoint. Per-MOT `mot.generation.usage`
        stays `None` because the OpenAI completions API only reports whole-batch usage.

        Args:
            actions (Sequence[Component[C] | CBlock]): Actions to generate completions for.
            ctx (Context): The current generation context.
            format (type[BaseModelSubclass] | None): Optional Pydantic model for
                structured output; passed as a guided-decoding parameter.
            model_options (dict | None): Per-call model options.
            tool_calls (bool): Ignored; tool calling is not supported on this endpoint.

        Returns:
            tuple[list[ModelOutputThunk], dict | None]: `(results, usage)` where
                `results` is a list of model output thunks, one per action, and
                `usage` is the whole-batch token-usage dict or `None`.

        Raises:
            openai.BadRequestError: If the request is invalid (e.g. when targeting an
                Ollama server that does not support batched completion requests).
        """
        await self.do_generate_walks(list(actions))

        extra_body = {}
        if format is not None:
            MelleaLogger.get_logger().warning(
                "The official OpenAI completion api does not accept response format / structured decoding; "
                "it will be passed as an extra arg."
            )

            # Some versions (like vllm's version) of the OpenAI API support structured decoding for completions requests.
            # It's dependent on the vllm version though. We check at backend init.
            if self._use_structured_output_for_raw:
                extra_body["structured_outputs"] = {"json": format.model_json_schema()}  # type: ignore
            else:
                extra_body["guided_json"] = format.model_json_schema()  # type: ignore
        if tool_calls:
            MelleaLogger.get_logger().warning(
                "The completion endpoint does not support tool calling at the moment."
            )

        model_opts = self._simplify_and_merge(model_options, is_chat_context=False)

        prompts = [self.formatter.print(action) for action in actions]

        backend_specific = self._make_backend_specific_and_remove(
            model_opts, is_chat_context=False
        )
        extra_body = self._merge_user_extra_body(
            extra_body, backend_specific.pop("extra_body", None)
        )

        try:
            completion_response: Completion = (
                await self._async_client.completions.create(
                    model=self._model_id,
                    prompt=prompts,
                    extra_body=extra_body,
                    **backend_specific,
                )
            )  # type: ignore
        except openai.BadRequestError as e:
            if openai_ollama_batching_error in e.message:
                MelleaLogger.get_logger().error(
                    "If you are trying to call `OpenAIBackend._generate_from_raw while targeting an ollama server, "
                    "your requests will fail since ollama doesn't support batching requests."
                )
            raise

        # Necessary for type checker.
        assert isinstance(completion_response, Completion)

        usage_dump = (
            completion_response.usage.model_dump()
            if completion_response.usage
            else None
        )

        results = []
        for response, action, prompt in zip(
            completion_response.choices, actions, prompts
        ):
            output = ModelOutputThunk(response.text)
            # There is no context for generate_from_raw for now
            output._call.context = None
            output._call.action = action
            output._call.model_options = model_opts
            output.raw = RawProviderResponse(
                provider=self._provider, response=response.model_dump()
            )
            output.generation.model = self._model_id
            output.generation.provider = self._provider

            output.parsed_repr = (
                action.parse(output) if isinstance(action, Component) else output.value
            )

            generate_log = GenerateLog()
            generate_log.prompt = prompt
            generate_log.backend = f"openai::{self.model_id!s}"
            generate_log.model_options = model_opts
            generate_log.date = datetime.datetime.now()
            generate_log.model_output = completion_response
            generate_log.extra = {"seed": model_opts.get("seed", None)}
            generate_log.action = action
            output._generate_log = generate_log

            results.append(output)

        return results, usage_dump

    @property
    def base_model_name(self):
        """Returns the base_model_id of the model used by the backend. For example, `granite-3.3-8b-instruct` for `ibm-granite/granite-3.3-8b-instruct`."""
        if "/" in self._model_id:
            return self._model_id.split("/")[1]
        else:
            return self._model_id
