# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model backend wrapping the Ollama Python SDK."""

import asyncio
import datetime
import functools
import json
import threading
from collections.abc import AsyncIterator, Coroutine, Sequence
from typing import Any

import httpx
import ollama
import yaml
from tqdm import tqdm

from ..backends import ModelIdentifier, model_ids
from ..core import (
    BaseModelSubclass,
    C,
    CBlock,
    Component,
    Context,
    GenerateLog,
    GenerateType,
    ImageUrlBlock,
    MelleaLogger,
    ModelOutputThunk,
    ModelToolCall,
    RawProviderResponse,
)
from ..core.base import AbstractMelleaTool
from ..formatters import ChatFormatter, TemplateFormatter, granite as granite_formatters
from ..formatters.granite.intrinsics import AdapterNotFoundError
from ..helpers import (
    DEFAULT_CHUNK_TIMEOUT,
    ClientCache,
    get_current_event_loop,
    has_user_content,
    merge_provider_fields,
    message_to_openai_message,
    messages_to_docs,
    send_to_queue,
    should_replay_reasoning,
)
from ..stdlib.components import Intrinsic, Message
from ..stdlib.requirements import ALoraRequirement, LLMaJRequirement, Requirement
from ..telemetry.context import generate_request_id, with_context
from .adapters._core import (
    Adapter as _AdapterCore,
    Identity,
    PromptBinding,
    ServerMediatedBinding,
)
from .adapters.adapter import (
    AdapterInput,
    AdapterMixin,
    _composed_adapter_key,
    _format_adapter_type_filter,
    _normalize_adapter_type_filter,
    _obtain_prompt_io_yaml_config,
    _register_available_composed_adapter,
    _validate_registered_type,
    validate_prompt_config,
)
from .adapters.catalog import AdapterType, fetch_intrinsic_metadata
from .adapters.io_contracts import get_io_contract
from .backend import FormatterBackend
from .model_options import ModelOption
from .tools import add_tools_from_context_actions, add_tools_from_model_options

format: None = None  # typing this variable in order to shadow the global format function and ensure mypy checks for errors


def _to_chat_completion_dict(response: ollama.ChatResponse) -> dict:
    """Convert an Ollama chat response into the OpenAI-shaped dict the intrinsic result processor reads.

    Args:
        response: A non-streaming Ollama chat response.

    Returns:
        dict: A chat completion dict with one choice, carrying the message content
            and, when present, per-token logprobs with their top alternatives.
    """
    logprobs = None
    if response.logprobs:
        logprobs = {
            "content": [
                {
                    "token": lp.token,
                    "logprob": lp.logprob,
                    "top_logprobs": [
                        {"token": t.token, "logprob": t.logprob}
                        for t in lp.top_logprobs or []
                    ],
                }
                for lp in response.logprobs
            ]
        }
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response.message.content or "",
                },
                "logprobs": logprobs,
                "finish_reason": response.done_reason,
            }
        ]
    }


def _strip_data_uri_prefix(images: list[str]) -> list[str]:
    """Strip data URI prefix from base64 image strings for Ollama.

    Ollama expects raw base64 strings without the 'data:image/...;base64,' prefix.
    This function removes the prefix if present, leaving just the base64 data.

    Args:
        images: List of base64 image strings, potentially with data URI prefixes.

    Returns:
        List of base64 strings with data URI prefixes removed.
    """
    stripped = []
    for img in images:
        # Check if the string has a data URI prefix and remove it
        if "data:" in img and "base64," in img:
            img = img.split("base64,")[1]
        stripped.append(img)
    return stripped


def _to_ollama_tool_calls(openai_tool_calls: list[dict[str, Any]]) -> list[dict]:
    """Translate OpenAI-shaped assistant tool calls into Ollama's native shape.

    `Message.tool_calls` stores the OpenAI shape (`{"id", "type", "function":
    {"name", "arguments": <JSON string>}}`). Ollama's native SDK diverges: each
    assistant tool call is `{"function": {"name", "arguments": <dict>}}` with no
    `id`/`type` and `arguments` parsed back into a dict.

    Malformed arguments are dropped, not defaulted: a tool call whose `arguments`
    is an unparsable JSON string or a non-string/non-dict value is logged at
    warning level and skipped entirely. Substituting empty args (`{}`) would
    silently replay a misread tool call with default arguments — worse than
    omitting it — so the call is excluded from the returned list instead. An
    empty or missing `arguments` (empty string, absent key) is a valid no-arg
    call and translates to `{}`.

    Args:
        openai_tool_calls: Assistant tool calls in the OpenAI-compatible shape.

    Returns:
        The same tool calls in Ollama's native shape, excluding any whose
        arguments could not be parsed.
    """
    translated: list[dict] = []
    for tc in openai_tool_calls:
        fn = tc.get("function", {}) or {}
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            if not raw_args:
                # Empty string is a valid no-argument call.
                args = {}
            else:
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    MelleaLogger.get_logger().warning(
                        "Dropping assistant tool call %r: arguments are not valid "
                        "JSON (%r). Skipping rather than replaying with default "
                        "empty arguments.",
                        fn.get("name"),
                        raw_args,
                    )
                    continue
            if not isinstance(args, dict):
                # Valid JSON, but not an object (e.g. a bare list or scalar).
                MelleaLogger.get_logger().warning(
                    "Dropping assistant tool call %r: arguments parsed to a "
                    "%s, not an object. Skipping rather than replaying with "
                    "default empty arguments.",
                    fn.get("name"),
                    type(args).__name__,
                )
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            MelleaLogger.get_logger().warning(
                "Dropping assistant tool call %r: arguments have unsupported "
                "type %s (expected a JSON string or dict). Skipping rather than "
                "replaying with default empty arguments.",
                fn.get("name"),
                type(raw_args).__name__,
            )
            continue
        translated.append({"function": {"name": fn.get("name"), "arguments": args}})
    return translated


class OllamaModelBackend(FormatterBackend, AdapterMixin):
    """A model that uses the Ollama Python SDK for local inference.

    Args:
        model_id (str | ModelIdentifier): Ollama model ID. If a
            `ModelIdentifier` is passed, its `ollama_name` attribute must
            be set.
        formatter (ChatFormatter | None): Formatter for rendering components.
            Defaults to a `TemplateFormatter`. Only `LocalHFBackend` supports
            LLMON, so an `LLMONFormatter` or a registered LLMON model raises
            `ValueError`.
        base_url (str | None): Ollama server endpoint; defaults to
            `env(OLLAMA_HOST)` or `http://localhost:11434`.
        model_options (dict | None): Default model options for generation requests.
            These are merged into every call, so they act as backend-wide defaults
            (per-call `model_options` take precedence). See `ModelOption` for the
            available options; on a thinking-capable model, `ModelOption.THINKING`
            set here controls reasoning across every call for the lifetime of the
            backend.
        timeout (float | None): Per-operation HTTP timeout in seconds (connect,
            read, write, pool). Defaults to 300 s. For streaming requests this
            bounds the wait between consecutive chunks; for non-streaming requests
            it bounds total time-to-response. Pass `None` to use the upstream
            `ollama` SDK default (no timeout).
        adapter_models (dict[str, str] | None): Mapping from adapter function name
            (e.g. `"uncertainty"`) to the Ollama model tag that bundles that
            adapter (e.g. `"mellea-test/uncertainty-alora:latest"`). Ollama
            bundles one adapter per model, so each adapter function is served by
            its own tag. An adapter function not listed here cannot be generated
            with: `resolve_adapter` and `_generate_from_intrinsic` both raise
            `ValueError` rather than silently running the base model.
        adapter_base_model_name (str | None): Hugging Face base-model directory
            name used to find an adapter's `io.yaml` (for example,
            `"granite-4.1-3b"`). Required when `model_id` is itself a bundled
            Ollama adapter tag rather than a known base-model tag.
        default_to_constraint_checking_alora (bool): If `False`, deactivates
            automatic rerouting of a plain `Requirement` to the
            `requirement-check` adapter. Matches `OpenAIBackend` and
            `LocalHFBackend`.

    Attributes:
        to_mellea_model_opts_map (dict): Mapping from Ollama-specific option names
            to Mellea `ModelOption` sentinel keys.
        from_mellea_model_opts_map (dict): Mapping from Mellea `ModelOption`
            sentinel keys to Ollama-specific option names.

    Raises:
        ValueError: If `model_id` is a `ModelIdentifier` with no `ollama_name` set.
        ConnectionError: If the Ollama server is not running at `base_url`.
        OSError: If the model cannot be pulled from the Ollama library.
    """

    _supports_composed_adapters = True

    def __init__(
        self,
        model_id: str | ModelIdentifier = model_ids.IBM_GRANITE_4_2_3B,
        formatter: ChatFormatter | None = None,
        base_url: str | None = None,
        model_options: dict | None = None,
        timeout: float | None = 300.0,
        adapter_models: dict[str, str] | None = None,
        adapter_base_model_name: str | None = None,
        default_to_constraint_checking_alora: bool = True,
    ):
        """Initialize an Ollama backend, connecting to the server and pulling the model if needed."""
        super().__init__(
            model_id=model_id,
            formatter=(
                formatter
                if formatter is not None
                else TemplateFormatter(model_id=model_id)
            ),
            model_options=model_options,
        )
        # Resolve to a concrete ollama model name; raises ValueError if no ollama_name is set.
        ollama_model_id = (
            model_id.ollama_name if isinstance(model_id, ModelIdentifier) else model_id
        )
        if ollama_model_id is None or ollama_model_id == "":
            raise ValueError(
                "Cannot create OllamaModelBackend: the ModelIdentifier has no ollama_name set. "
                "Check mellea/backends/model_ids.py and ensure the constant you are using "
                "has an ollama_name value, or pass the Ollama model tag as a plain string."
            )
        self._model_id: str = ollama_model_id
        self._provider: str = "ollama"

        self._added_adapters: dict[str, _AdapterCore] = {}
        self._composed_adapter_configs: dict[str, dict] = {}
        self._adapter_models: dict[str, str] = adapter_models or {}
        self._adapter_base_model_name = adapter_base_model_name
        self.default_to_constraint_checking_alora = default_to_constraint_checking_alora
        # Coalesces concurrent resolve_adapter() calls for the same name so they
        # don't redundantly re-download/re-parse the same io.yaml (resolve_adapter
        # is invoked from a worker thread via asyncio.to_thread).
        self._resolve_adapter_lock = threading.Lock()
        # Makes add_adapter()'s checks and registry writes atomic.
        self._adapter_lock = threading.RLock()

        # Setup the client and ensure that we have the model available.
        self._base_url = base_url
        self._timeout = timeout
        client_kwargs: dict[str, Any] = {}
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self._client_kwargs = client_kwargs
        self._client = ollama.Client(base_url, **client_kwargs)

        self._client_cache: ClientCache = ClientCache(
            2, aclose=lambda client: client._client.aclose()
        )

        # Call once to set up an async client and prepopulate the cache.
        _ = self._async_client

        if not self._check_ollama_server():
            err = f"could not create OllamaModelBackend: ollama server not running at {base_url}"
            MelleaLogger.get_logger().error(err)
            raise ConnectionError(err)
        if not self._pull_ollama_model():
            err = (
                f"Model '{self._model_id}' could not be pulled from the Ollama library. "
                f"Check that the model name is correct (run 'ollama list' to see locally "
                f"available models, or 'ollama pull {self._model_id}' to fetch it manually)."
            )
            MelleaLogger.get_logger().error(err)
            raise OSError(err)

        # A mapping of common options for this backend mapped to their Mellea ModelOptions equivalent.
        # These are usually values that must be extracted before hand or that are common among backend providers.
        self.to_mellea_model_opts_map = {
            "system": ModelOption.SYSTEM_PROMPT,
            "think": ModelOption.THINKING,
            "num_ctx": ModelOption.CONTEXT_WINDOW,
            "num_predict": ModelOption.MAX_NEW_TOKENS,
            "seed": ModelOption.SEED,
            "tools": ModelOption.TOOLS,
            "stream": ModelOption.STREAM,
            "stop": ModelOption.STOP_SEQUENCES,
        }

        # A mapping of Mellea specific ModelOptions to the specific names for this backend.
        # These options should almost always be a subset of those specified in the `to_mellea_model_opts_map`.
        # Usually, values that are intentionally extracted while prepping for the backend generate call
        # will be omitted here so that they will be removed when model_options are processed
        # for the call to the model.
        self.from_mellea_model_opts_map = {
            ModelOption.CONTEXT_WINDOW: "num_ctx",
            ModelOption.MAX_NEW_TOKENS: "num_predict",
            ModelOption.SEED: "seed",
            ModelOption.STOP_SEQUENCES: "stop",
        }

    @property
    def base_model_name(self) -> str:
        """Return the short base model name used for adapter config lookup.

        Adapter configs are laid out by Hugging Face model name, so a known
        Ollama tag is mapped back to it (e.g. `"granite4.1:3b"` to
        `"granite-4.1-3b"`). Unknown tags are returned unchanged.

        Returns:
            str: The short base model name.
        """
        if self._adapter_base_model_name is not None:
            return self._adapter_base_model_name
        for ident in vars(model_ids).values():
            if (
                isinstance(ident, ModelIdentifier)
                and ident.ollama_name == self._model_id
                and ident.hf_model_name
            ):
                return ident.hf_model_name.split("/")[-1]
        return self._model_id

    def add_adapter(self, adapter: AdapterInput, *, config: dict | None = None) -> None:
        """Register an adapter with this backend.

        Ollama serves adapter weights bundled into a model, so Mellea only
        registers the adapter's I/O contract and raw `io.yaml` configuration.
        The configured Ollama model tag activates the adapter at generation
        time. A `PromptBinding` (a weightless prompt fallback) runs against
        the base model instead.

        Args:
            adapter (AdapterInput): A composed adapter with a
                `ServerMediatedBinding` or a `PromptBinding`.
            config (dict | None): Parsed `io.yaml` configuration for the
                adapter. Required for a `ServerMediatedBinding` because a
                composed adapter does not retain the raw configuration that
                powers the legacy rewriter; fetched from the catalog when
                omitted for a `PromptBinding`.

        Raises:
            TypeError: If `adapter` does not use `ServerMediatedBinding` or
                `PromptBinding`.
            ValueError: If `config` is omitted for a server-mediated adapter.
            ValueError: If a prompt config has no usable `instruction`.
            ValueError: If a different adapter for the same name or capability
                is already registered.
        """
        if not isinstance(adapter, _AdapterCore) or not isinstance(
            adapter.weights, ServerMediatedBinding | PromptBinding
        ):
            raise TypeError(
                "OllamaModelBackend only supports composed Adapters with a "
                "ServerMediatedBinding or a PromptBinding. "
                f"Got: {type(adapter).__name__}"
            )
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
        if config is None:
            raise ValueError(
                f"No io.yaml config given for server-mediated adapter "
                f"{adapter.identity.name!r}; registering it without one would "
                "leave it discoverable but unable to generate."
            )
        key = _composed_adapter_key(adapter)
        with self._adapter_lock:
            if key in self._added_adapters:
                MelleaLogger.get_logger().warning(
                    f"attempted to add adapter {key!r} but it is already "
                    "registered; refusing to overwrite it."
                )
                return
            self._check_one_adapter_per_capability(adapter)
            self._added_adapters[key] = adapter
            self._composed_adapter_configs[key] = config

    def list_adapters(self) -> list[str]:
        """Return qualified names of all registered adapters.

        Returns:
            list[str]: Qualified adapter names.
        """
        return list(self._added_adapters.keys())

    def resolve_adapter(
        self, name: str, adapter_types: tuple[AdapterType, ...] | None = None
    ) -> _AdapterCore:
        """Find or register an Ollama model-mediated adapter by capability name.

        The model tag selected through `adapter_models` contains the adapter
        weights. Mellea downloads only the catalogued `io.yaml`, which
        rewrites requests and processes the structured response. Without a
        usable tag, resolves the catalog's prompt fallback for the base model
        instead, run against `model_id`.

        Concurrent calls for the same `name` are coalesced onto a single
        cold resolve rather than each independently re-downloading and
        re-parsing the same `io.yaml`.

        Args:
            name (str): Catalogued adapter function name.
            adapter_types (tuple[AdapterType, ...] | None): Adapter types this
                resolve may register; `None` allows any. Ollama cannot read the
                type from the model tag, so it assumes the catalog's preferred
                type, and the filter can only accept or refuse that type.

        Returns:
            _AdapterCore: The registered server-mediated or prompt adapter.

        Raises:
            ValueError: If `name` has no entry in `adapter_models` and
                `adapter_types` excludes `"prompt"`, or if the catalogued
                `io.yaml` is invalid.
            ValueError: If `adapter_types` is an empty tuple.
            ValueError: If `name` is already registered as a type not in
                `adapter_types`.
            ValueError: If the configured model tag serves `name` as a type not
                in `adapter_types` and `adapter_types` excludes `"prompt"`.
            AdapterNotFoundError: If there is no usable tag and no prompt
                fallback is published for `name` on the base model.
            ImportError: If `huggingface_hub` is not installed.
            KeyError: If registration does not yield a discoverable adapter.
        """
        allowed = _normalize_adapter_type_filter(adapter_types)
        found = self._find_adapter(name)
        if found is not None:
            return _validate_registered_type(self, name, found, allowed)
        with self._resolve_adapter_lock:
            return self._resolve_adapter_uncoalesced(name, allowed)

    def _resolve_adapter_uncoalesced(
        self, name: str, allowed: frozenset[str] | None = None
    ) -> _AdapterCore:
        """Cold-resolve path for `resolve_adapter`, run under `_resolve_adapter_lock`."""
        found = self._find_adapter(name)
        if found is not None:
            return _validate_registered_type(self, name, found, allowed)

        metadata = fetch_intrinsic_metadata(name)
        # Prefer aLoRA (shares the base model's KV cache) where the catalog
        # says it's published; fall back to LoRA otherwise (e.g. citations,
        # hallucination_detection, context-attribution ship LoRA only).
        use_alora = AdapterType.ALORA in metadata.adapter_types
        adapter_type = AdapterType.ALORA if use_alora else AdapterType.LORA
        # A configured tag wins unless `allowed` excludes the type Ollama assumes
        # it serves. Without a usable tag, fall back to the catalog's prompt (if
        # `allowed` permits it).
        fallback_to_prompt = allowed is None or AdapterType.PROMPT.value in allowed
        tag_error: ValueError | None = None
        if name not in self._adapter_models:
            tag_error = ValueError(
                f"No Ollama model tag configured for adapter function {name!r}; "
                "add one to `adapter_models` before resolving it."
            )
        elif allowed is not None and adapter_type.value not in allowed:
            tag_error = ValueError(
                f"Adapter function {name!r} is not available as "
                f"{_format_adapter_type_filter(allowed)} on this backend: Ollama "
                f"assumes model tag {self._adapter_models[name]!r} serves it as "
                f"{adapter_type.value!r}, the catalog's preferred type, since it "
                "cannot read the type from the tag."
            )
        try:
            if tag_error is not None:
                if not fallback_to_prompt:
                    raise tag_error
                if name in self._adapter_models:
                    MelleaLogger.get_logger().debug(
                        f"{tag_error} Trying the prompt fallback."
                    )
                try:
                    _register_available_composed_adapter(
                        self,
                        name,
                        self.base_model_name,
                        metadata,
                        frozenset({AdapterType.PROMPT.value}),
                    )
                except AdapterNotFoundError:
                    raise AdapterNotFoundError(
                        f"{tag_error} No prompt fallback for adapter function "
                        f"{name!r} on base model {self.base_model_name!r} is "
                        "published either."
                    ) from tag_error
                found = self._find_adapter(name)
                if found is None:
                    raise KeyError(f"Adapter {name!r} not found after registration")
                return found
            config_path = granite_formatters.intrinsics.obtain_io_yaml(
                name,
                self.base_model_name,
                metadata.repo_id,
                revision=metadata.revision,
                adapter_type=adapter_type.value,
            )
        except ModuleNotFoundError as e:
            if e.name != "huggingface_hub":
                raise
            raise ImportError(
                "Ollama adapter functions require Hugging Face Hub support. "
                "Install it with `uv sync --extra switch`."
            ) from e
        with config_path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, dict):
            raise ValueError(
                f"Adapter configuration at {config_path} must be a mapping, "
                f"got {type(config).__name__}."
            )

        self.add_adapter(
            _AdapterCore(
                identity=Identity(
                    name=name,
                    adapter_type=adapter_type.value,
                    capability=metadata.effective_capability,
                ),
                io_contract=get_io_contract(name),
                weights=ServerMediatedBinding(),
            ),
            config=config,
        )
        found = self._find_adapter(name)
        if found is None:
            raise KeyError(f"Adapter {name!r} not found after registration")
        return found

    def _check_ollama_server(self) -> bool:
        """Requests generic info about the Ollama server to ensure it's running."""
        try:
            self._client.ps()
        except (ConnectionError, httpx.TimeoutException, httpx.ConnectError):
            return False
        return True

    def is_model_available(self, model_name: str) -> bool:
        """Checks if a specific Ollama model is available locally.

        Matching is case-insensitive and compares the full tag, defaulting to
        "latest" when `model_name` doesn't specify one — the same resolution
        Ollama itself applies. So "llama3" matches an installed "llama3:latest"
        but not "llama3:8b-instruct-q4".

        Args:
          model_name: The name of the model to check for (e.g., "llama2").

        Returns:
          True if the model is available, False otherwise.

        Raises:
          RuntimeError: If `close` or `aclose` has already closed this backend.
        """
        # Guarded because the `except` below would otherwise turn "this backend is
        # closed" into a plain `False`, which reads as "the model isn't there".
        self._raise_if_closed()
        target = model_name if ":" in model_name else f"{model_name}:latest"
        target = target.lower()
        try:
            models = self._client.list()
        except Exception as e:
            MelleaLogger.get_logger().warning(
                f"Failed to list local Ollama models: {e}"
            )
            return False
        for model in models["models"]:
            # Skip entries with no name rather than aborting the whole scan.
            if model.model is not None and model.model.lower() == target:
                return True
        return False

    def _pull_ollama_model(self) -> bool:
        """Either gets the cached ollama model or else attempts to pull the provided model from Ollama. Raises an exception of the model cannot be pulled.

        This code was generated by ChatGPT.
        """
        # shortcut --  if model is in list-- don't try to pull
        if self.is_model_available(self._model_id):
            return True

        try:
            MelleaLogger.get_logger().debug(
                f"Loading/Pulling model from Ollama: {self._model_id}"
            )
            stream = self._client.pull(self._model_id, stream=True)
            progress_bars = {}
            for update in stream:
                status = update.status
                digest = update.digest
                completed = update.completed or 0
                total = update.total or 0
                # Only track digests with a known total
                if digest and total > 0:
                    if digest not in progress_bars:
                        progress_bars[digest] = tqdm(
                            total=total,
                            desc=f"{status} {digest[:12]}",
                            unit="B",
                            unit_scale=True,
                            leave=False,
                        )
                    pbar = progress_bars[digest]
                    delta = completed - pbar.n
                    if delta > 0:
                        pbar.update(delta)
            # Close all progress bars
            for pbar in progress_bars.values():
                pbar.close()
            return True
        except (ollama.ResponseError, httpx.TimeoutException, httpx.ConnectError):
            return False

    @property
    def _async_client(self) -> ollama.AsyncClient:
        """Ollama's client gets tied to a specific event loop. Reset it if needed here.

        Raises:
            RuntimeError: If `close` or `aclose` has already closed this backend.
        """
        # Every generation path reaches its client through here, so this is where reuse
        # after close() has to stop: the cache is empty by then, and building a client
        # into it would hold sockets for the life of the process.
        self._raise_if_closed()
        # get_or_create, not get/put: sync callers all key on None, so two threads
        # calling in would otherwise each build a client and leak one of them.
        return self._client_cache.get_or_create(
            get_current_event_loop(),
            lambda: ollama.AsyncClient(self._base_url, **self._client_kwargs),
        )

    def close(self) -> None:
        """Close the sync and cached async Ollama clients, releasing their sockets.

        Safe to call more than once; subsequent calls close nothing further.

        Teardown only, not a reset: the backend is marked closed, and generating with
        it afterwards raises `RuntimeError` instead of reopening a client. Build a new
        backend to keep generating.
        """
        # Marked closed before anything is closed: the flag is what stops a concurrent
        # caller from rebuilding a client into the cache `clear()` is about to empty.
        self._closed = True
        sync_client = getattr(self._client, "_client", None)
        if sync_client is not None:
            try:
                sync_client.close()
            except Exception as e:
                MelleaLogger.get_logger().debug(f"Failed to close Ollama client: {e}")
        self._client_cache.clear()

    async def aclose(self) -> None:
        """Async counterpart to `close`.

        Safe to call more than once; subsequent calls close nothing further. Leaves
        the backend closed to reuse on the same terms as `close`.
        """
        self._closed = True
        sync_client = getattr(self._client, "_client", None)
        if sync_client is not None:
            try:
                sync_client.close()
            except Exception as e:
                MelleaLogger.get_logger().debug(f"Failed to close Ollama client: {e}")
        await self._client_cache.aclear()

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
        backend_model_opts = ModelOption.replace_keys(
            self.model_options, self.to_mellea_model_opts_map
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

    def _warn_if_tool_schema_is_trimmed(
        self, tools: dict[str, AbstractMelleaTool]
    ) -> None:
        """Warn once per tool when the `ollama` client drops part of a parameter's schema.

        The `ollama` client re-validates every tool into its own `Tool` model, which keeps
        only the keywords it declares. A parameter that carries `properties`, `required` or
        `anyOf` (a Pydantic-model parameter, or `Model | None`) therefore reaches the model
        without them. `OpenAIBackend` against Ollama's `/v1` endpoint sends the schema as is.

        Args:
            tools: The tools about to be sent, keyed by name.
        """
        # Read from the installed client so the warning stops once upstream keeps these keywords.
        dropped_by_client = {"properties", "required", "anyOf"} - set(
            ollama.Tool.Function.Parameters.Property.model_fields
        )
        for name, tool in tools.items():
            # Keyed by tool name only, on purpose. A later tool with the same name but a
            # different schema does not warn again. One warning per name is enough in practice.
            warn_key = f"ollama_tool_schema_trimmed:{name}"
            if warn_key in self._warned_about:
                continue
            parameters = tool.as_json_tool.get("function", {}).get("parameters", {})
            trimmed = {
                param: sorted(dropped_by_client & schema.keys())
                for param, schema in (parameters.get("properties") or {}).items()
                if isinstance(schema, dict) and dropped_by_client & schema.keys()
            }
            if not trimmed:
                continue
            self._warned_about.add(warn_key)
            details = "; ".join(f"`{p}` loses {k}" for p, k in trimmed.items())
            # The client has already resolved `base_url`/`OLLAMA_HOST` into a full URL;
            # httpx keeps a trailing slash when the URL has a path, hence the rstrip.
            # `_client` is private to `ollama.Client`; fall back to the configured URL if it goes away.
            inner = getattr(self._client, "_client", None)
            base_url = (
                getattr(inner, "base_url", None)
                or self._base_url
                or "http://127.0.0.1:11434"
            )
            v1_url = f"{str(base_url).rstrip('/')}/v1"
            MelleaLogger.get_logger().warning(
                f"Tool '{name}': the `ollama` client drops parts of these parameter schemas "
                f"before the request is sent ({details}), so the model may not see their "
                f"fields. Use `OpenAIBackend(base_url='{v1_url}', "
                "api_key='ollama')` for tools with Pydantic-model or `Model | None` "
                "parameters."
            )

    def _make_backend_specific_and_remove(
        self, model_options: dict[str, Any]
    ) -> dict[str, Any]:
        """Maps specified Mellea specific keys to their backend specific version and removes any remaining Mellea keys.

        Args:
            model_options: the model_options for this call

        Returns:
            a new dict
        """
        for opt, field in (
            (ModelOption.LOGITS, "generation.logits"),
            (ModelOption.RAW_LOGITS, "generation.raw_logits"),
        ):
            if model_options.get(opt) and opt not in self._warned_about:
                self._warned_about.add(opt)
                MelleaLogger.get_logger().warning(
                    f"{opt!r} is not supported by the Ollama backend; {field} will be None."
                )

        backend_specific = ModelOption.replace_keys(
            model_options, self.from_mellea_model_opts_map
        )
        return ModelOption.remove_special_keys(backend_specific)

    async def _generate_from_intrinsic(
        self,
        action: Intrinsic,
        ctx: Context,
        *,
        model_options: dict[str, Any],
        tool_calls: bool = False,
    ) -> ModelOutputThunk:
        """Generate a completion for an intrinsic action via the Ollama chat API.

        Applies the intrinsic's I/O rewriter to transform the conversation, sends
        it to the Ollama model that bundles the adapter, and post-processes the
        model output through the intrinsic's result processor. The adapter is
        activated by the instruction text the rewriter appends to the
        conversation, so no extra request field is needed. A prompt fallback
        sends the same rewritten conversation to the base model instead.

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
            ValueError: If no adapter is registered for the requested intrinsic.
            ValueError: If the registered adapter has no cached `io.yaml`.
        """
        if not ctx.is_chat_context:
            raise NotImplementedError("Intrinsics require a chat context.")

        # Intrinsics don't support streaming because of their post-processing step.
        if model_options.get(ModelOption.STREAM, False):
            raise NotImplementedError(
                "Intrinsics do not support streaming due to structured output parsing."
            )

        adapter = self._find_adapter(action.intrinsic_name)
        if adapter is None:
            hint = "" if action.metadata.repo_id else " (no catalog entry)"
            raise ValueError(
                f"backend ({self}) has no adapter for processing adapter function: "
                f"{action.intrinsic_name}{hint}"
            )
        key = _composed_adapter_key(adapter)
        intrinsic_config = self._composed_adapter_configs.get(key)
        if intrinsic_config is None:
            raise ValueError(
                f"No io.yaml config cached for server-mediated adapter {key!r}; "
                "register it via add_adapter() or resolve_adapter()."
            )

        # Ollama's chat API has no extra_body passthrough (unlike the OpenAI-
        # compatible endpoints this rewriter otherwise targets). If the
        # io.yaml leaves `docs_as_message` unset, force an encoding here so the
        # rewriter (encode) and result processor (decode) agree on where
        # documents live. Encoding them into the message without updating
        # this config would leave the result processor still looking for
        # documents in `extra_body`, where they no longer are — it would
        # silently decode zero document sentences instead of raising.
        # A prompt runs on any model, whose chat template may drop the
        # `document <id>` roles Granite templates render, so it gets "json".
        if not intrinsic_config.get("docs_as_message"):
            encoding = "json" if isinstance(adapter.weights, PromptBinding) else "roles"
            intrinsic_config = {**intrinsic_config, "docs_as_message": encoding}

        linearized_context = ctx.view_for_generation()
        assert linearized_context is not None, (
            "If ctx.is_chat_context, then the context should be linearizable."
        )

        # NOTE: Explicitly do not add the action to the context here.
        #       Intrinsics modify the context through their rewriters.
        messages: list[Message] = self.formatter.to_chat_messages(linearized_context)

        system_prompt = model_options.get(ModelOption.SYSTEM_PROMPT, "")
        conversation: list[dict] = []
        if system_prompt != "":
            conversation.append({"role": "system", "content": system_prompt})
        conversation.extend(
            [message_to_openai_message(m, provider=self._provider) for m in messages]
        )

        docs = messages_to_docs(messages)
        if not docs:
            intrinsic_config = {**intrinsic_config, "docs_as_message": None}

        rewriter = granite_formatters.IntrinsicsRewriter(
            config_dict=intrinsic_config, model_name=adapter.identity.name
        )
        result_processor = granite_formatters.IntrinsicsResultProcessor(
            config_dict=intrinsic_config
        )

        # `docs_as_message` would turn an empty list into an empty documents message.
        request_json: dict = {
            "messages": conversation,
            "extra_body": {"documents": docs} if docs else {},
        }

        rewritten = rewriter.transform(request_json, **action.intrinsic_kwargs)

        tools: dict[str, AbstractMelleaTool] = dict()
        if tool_calls:
            add_tools_from_model_options(tools, model_options)
            add_tools_from_context_actions(tools, ctx.actions_for_available_tools())
            MelleaLogger.get_logger().info(f"Tools for call: {tools.keys()}")
            self._warn_if_tool_schema_is_trimmed(tools)

        # io.yaml parameters are defaults, user model options override them
        params = dict(rewriter.parameters)
        params.pop("model", None)
        if "max_completion_tokens" in params:
            params[ModelOption.MAX_NEW_TOKENS] = params.pop("max_completion_tokens")
        model_opts = ModelOption.merge_model_options(params, model_options)
        logprobs = model_opts.pop("logprobs", None)
        top_logprobs = model_opts.pop("top_logprobs", None)

        # A prompt fallback runs against the base model.
        if isinstance(adapter.weights, PromptBinding):
            adapter.weights.activate()
            model = self._model_id
        else:
            # Each adapter function is served by its own ollama model tag.
            # `ServerMediatedBinding` doesn't yet carry its own server target
            # (issue #1633), so it's not enough that `_find_adapter` above found
            # a registered adapter — that only proves it's discoverable, not that
            # we know which tag serves it. An adapter added directly via
            # add_adapter() (bypassing adapter_models) would otherwise silently
            # fall back to the plain base model here.
            if action.intrinsic_name not in self._adapter_models:
                raise ValueError(
                    f"No Ollama model tag configured for adapter function "
                    f"{action.intrinsic_name!r}; add one to `adapter_models` "
                    "before generating with it."
                )
            model = self._adapter_models[action.intrinsic_name]

        messages_dicts = []
        for m in rewritten.messages:
            d = m.model_dump(exclude_unset=True)
            if "role" not in d:
                d["role"] = m.role
            messages_dicts.append(d)

        chat_response: Coroutine[Any, Any, ollama.ChatResponse] = (
            self._async_client.chat(
                model=model,
                messages=messages_dicts,
                tools=[t.as_json_tool for t in tools.values()],
                think=model_opts.get(ModelOption.THINKING, None),
                stream=False,
                options=self._make_backend_specific_and_remove(model_opts),
                format=rewriter.config["response_format"],
                logprobs=logprobs,
                top_logprobs=top_logprobs,
            )
        )  # type: ignore

        output = ModelOutputThunk(None)
        output._gen.start = datetime.datetime.now()
        output._call.context = linearized_context
        output._call.action = action
        output._call.model_options = model_opts

        async def granite_formatters_processing(
            mot: ModelOutputThunk,
            chunk: ollama.ChatResponse,
            rewritten: granite_formatters.ChatCompletion,
            result_processor: granite_formatters.IntrinsicsResultProcessor,
        ):
            """Accumulate content and apply intrinsic result processing."""
            await self.processing(mot, chunk, tools=tools)

            try:
                res = result_processor.transform(
                    _to_chat_completion_dict(chunk), rewritten
                )
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Intrinsic did not return a JSON: {chunk.message.content}"
                ) from e

            mot._underlying_value = res.choices[0].message.content

        output._gen.process = functools.partial(
            granite_formatters_processing,
            rewritten=rewritten,
            result_processor=result_processor,
        )
        output._gen.post_process = functools.partial(
            self.post_processing, conversation=messages_dicts, tools=tools, _format=None
        )

        output.generation.model = model
        output.generation.provider = self._provider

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

        return output

    async def _generate_from_context(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[ModelOutputThunk[C], Context]:
        """Generate a completion for `action` given `ctx` via the Ollama chat API.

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
                unavailable (not registered on this backend, unresolvable, or
                missing an Ollama model tag).

        Returns:
            tuple[ModelOutputThunk[C], Context]: A thunk holding the (lazy) model output
                and an updated context that includes `action` and the new output.
        """
        assert ctx.is_chat_context, (
            "The ollama backend only supports chat-like contexts."
        )

        _model_id_str = str(getattr(self, "model_id", "unknown"))
        with with_context(request_id=generate_request_id(), model_id=_model_id_str):
            await self.do_generate_walk(action)

            model_opts = self._simplify_and_merge(model_options)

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

                # Check this before the adapter search below: an LLMaJRequirement
                # never reroutes, so there's no reason to pay for a resolve_adapter()
                # download (io.yaml fetch from the Hub) on its account.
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
                if (
                    alora_req_adapter is None
                    and reroute_to_alora
                    and adapter_name in self._adapter_models
                    and self._find_adapter(adapter_name) is None
                ):
                    try:
                        await asyncio.to_thread(self.resolve_adapter, adapter_name)
                    except Exception as e:
                        if isinstance(action, ALoraRequirement):
                            raise ValueError(
                                f"cannot validate an ALoraRequirement: the "
                                f"{adapter_name!r} adapter could not be resolved: {e}"
                            ) from e
                        MelleaLogger.get_logger().warning(
                            f"failed to resolve adapter {adapter_name!r} while "
                            f"attempting automatic requirement-check rerouting; "
                            f"defaulting to regular generation: {e}"
                        )
                    else:
                        alora_req_adapter = self._find_requirement_adapter(
                            adapter_name, explicit=isinstance(action, ALoraRequirement)
                        )
                # An adapter can be warm (added via add_adapter()) without a
                # matching adapter_models entry — the cold-resolve gate above
                # only protects the not-yet-added case. Generating with it
                # would hit the hard raise in _generate_from_intrinsic, so
                # a plain Requirement's best-effort reroute must degrade the
                # same way the not-found case below does, not propagate out
                # of validate(). A prompt fallback needs no tag.
                if (
                    alora_req_adapter is not None
                    and not isinstance(alora_req_adapter.weights, PromptBinding)
                    and adapter_name not in self._adapter_models
                ):
                    if isinstance(action, ALoraRequirement):
                        raise ValueError(
                            f"cannot validate an ALoraRequirement: adapter "
                            f"{adapter_name!r} is registered but has no Ollama model "
                            "tag in `adapter_models`. Map it to a model tag, or use a "
                            "plain Requirement."
                        )
                    MelleaLogger.get_logger().warning(
                        f"adapter {adapter_name!r} is registered but has no Ollama "
                        "model tag in `adapter_models`; defaulting to regular "
                        "generation"
                    )
                    alora_req_adapter = None
                if alora_req_adapter is None and reroute_to_alora:
                    if isinstance(action, ALoraRequirement):
                        raise ValueError(
                            f"cannot validate an ALoraRequirement: backend {self} has "
                            f"no usable {adapter_name!r} adapter. Register one with "
                            "backend.add_adapter() and map it to an Ollama model tag "
                            "in `adapter_models`, or use a plain Requirement."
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

            mot = await self.generate_from_chat_context(
                action,
                ctx,
                _format=format,
                model_options=model_options,
                tool_calls=tool_calls,
            )

        return mot, ctx.add(action).add(mot)

    async def generate_from_chat_context(
        self,
        action: Component[C] | CBlock | ModelOutputThunk,
        ctx: Context,
        *,
        _format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> ModelOutputThunk[C]:
        """Generate a new completion from the provided context using this backend's formatter.

        Treats the `Context` as a chat history and uses the `ollama.Client.chat()`
        interface to generate a completion. Returns a thunk that lazily resolves
        the model output.

        Args:
            action (Component[C] | CBlock): The component or content block to generate
                a completion for.
            ctx (Context): The current generation context (must be a chat context).
            _format (type[BaseModelSubclass] | None): Optional Pydantic model class for
                structured output decoding.
            model_options (dict | None): Per-call model options.
            tool_calls (bool): If `True`, expose available tools and parse responses.

        Returns:
            ModelOutputThunk[C]: A thunk holding the (lazy) model output.

        Ollama requires base64-encoded images, so any `ImageUrlBlock` in a
        message is fetched and encoded automatically before the request.

        Raises:
            RuntimeError: If not called from a thread with a running event loop.
            ValueError: If a message contains an `ImageUrlBlock` whose image
                cannot be downloaded or decoded.
            ValueError: If a message contains an `AudioBlock` or `AudioUrlBlock`;
                Ollama does not support audio input.
            ValueError: If no user-role message has non-whitespace text,
                images, audio, or documents.
        """
        # Start by awaiting any necessary computation.
        await self.do_generate_walk(action)

        model_opts = self._simplify_and_merge(model_options)

        linearized_context = ctx.view_for_generation()
        assert linearized_context is not None, (
            "Cannot generate from a non-linear context in a FormatterBackend."
        )
        # Convert our linearized context into a sequence of chat messages. Template formatters have a standard way of doing this.
        messages: list[Message] = self.formatter.to_chat_messages(linearized_context)
        # Add the final message.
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
        # construct the conversation from our messages, adding a system prompt at the first message if one was provided.
        conversation: list[dict] = []
        # We use system prompt None/empty-string semantics in a way that is consistent with Hugging Face and other libraries.
        # If the system prompt is None, the the default system prompt gets used.
        system_prompt = model_opts.get(ModelOption.SYSTEM_PROMPT, "")
        if system_prompt != "":
            conversation.append({"role": "system", "content": system_prompt})

        # NOTE: `self.formatter.to_chat_messages` explicitly skips `Message` objects. However, we need
        # to print `Message`s to correctly serialize any documents with the message. Do the printing here.
        replay_flags = should_replay_reasoning(messages, self._provider)
        for m, replay in zip(messages, replay_flags):
            image_values: list[str] | None = None
            if m.images is not None:
                # Ollama only accepts base64-encoded images, so URL images are
                # downloaded and encoded on the fly rather than rejected.
                # `resolve_base64` memoizes on the block, so re-using the same
                # block across turns downloads only once. The download is
                # blocking, so offload each one to a thread and run them
                # concurrently to avoid stalling the event loop; non-URL images
                # already carry their base64 value.
                image_values = [str(img.value) for img in m.images]
                url_downloads = {
                    i: asyncio.to_thread(img.resolve_base64)
                    for i, img in enumerate(m.images)
                    if isinstance(img, ImageUrlBlock)
                }
                if url_downloads:
                    downloaded = await asyncio.gather(*url_downloads.values())
                    for i, value in zip(url_downloads.keys(), downloaded):
                        image_values[i] = value
            if m.audio:
                raise ValueError(
                    "OllamaModelBackend does not support audio (AudioBlock/AudioUrlBlock). "
                    "Remove audio blocks before passing messages to Ollama."
                )
            message_dict: dict[str, Any] = {
                "role": m.role,
                "content": self.formatter.print(m),
                "images": (
                    _strip_data_uri_prefix(image_values) if image_values else None
                ),
            }
            # Ollama's native SDK carries reasoning under the `thinking` key (see
            # `chunk.message.thinking` on capture), not `reasoning_content`.
            if replay and m.thinking:
                message_dict["thinking"] = m.thinking
            # Honor component-declared tool metadata, translated to Ollama's native
            # shape (dict args, no id/type; tool-result turns key on `tool_name`).
            if m.tool_calls:
                message_dict["tool_calls"] = _to_ollama_tool_calls(m.tool_calls)
            if m.role == "tool":
                tool_name = m.tool_name or getattr(m, "name", None)
                if tool_name is not None:
                    message_dict["tool_name"] = tool_name
            # Merge any author-declared provider fields (Mellea's known fields win;
            # a target the request does not hit raises). Must run after the known
            # fields are set. Note: Ollama's SDK re-validates each message through a
            # pydantic model with the default `extra="ignore"`, so a field it does
            # not recognize is silently dropped here rather than sent — merging only
            # guarantees the field reaches the payload, not that Ollama honors it.
            message_dict = merge_provider_fields(
                message_dict, m.provider_fields, self._provider
            )
            conversation.append(message_dict)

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
                self._warn_if_tool_schema_is_trimmed(tools)
            MelleaLogger.get_logger().info(f"Tools for call: {tools.keys()}")
        # Extract top-level Ollama params that must not be forwarded into `options`.
        logprobs = model_opts.pop("logprobs", None)
        top_logprobs = model_opts.pop("top_logprobs", None)

        # Generate a chat response from ollama, using the chat messages. Can be either type since stream is passed as a model option.
        chat_response: Coroutine[
            Any, Any, AsyncIterator[ollama.ChatResponse] | ollama.ChatResponse
        ] = self._async_client.chat(
            model=self._model_id,
            messages=conversation,
            tools=[t.as_json_tool for t in tools.values()],
            think=model_opts.get(ModelOption.THINKING, None),
            stream=model_opts.get(ModelOption.STREAM, False),
            options=self._make_backend_specific_and_remove(model_opts),
            format=_format.model_json_schema() if _format is not None else None,  # type: ignore
            logprobs=logprobs,
            top_logprobs=top_logprobs,
        )  # type: ignore

        output = ModelOutputThunk(None)
        output._gen.start = datetime.datetime.now()
        output._call.context = linearized_context
        output._call.action = action
        output._call.model_options = model_opts

        # Processing functions only pass the ModelOutputThunk (and current chunk of response). Bind the other vars necessary for
        # each processing step.
        output._gen.process = functools.partial(self.processing, tools=tools)
        output._gen.post_process = functools.partial(
            self.post_processing,
            conversation=conversation,
            tools=tools,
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

            # Use `create_task` so that we don't have to specifically await this task before it starts executing.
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

    async def _generate_from_raw(
        self,
        actions: Sequence[Component[C] | CBlock],
        ctx: Context,
        *,
        format: type[BaseModelSubclass] | None = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[list[ModelOutputThunk], dict[str, Any] | None]:
        """Generate completions for multiple actions without chat templating via Ollama.

        Passes formatted prompt strings directly to Ollama's generate endpoint.
        Requests are submitted concurrently to make use of Ollama's concurrency support.

        Args:
            actions (Sequence[Component[C] | CBlock]): Actions to generate completions for.
            ctx (Context): The current generation context.
            format (type[BaseModelSubclass] | None): Optional Pydantic model for
                structured output decoding.
            model_options (dict | None): Per-call model options.
            tool_calls (bool): Ignored; tool calling is not supported on this endpoint.

        Returns:
            tuple[list[ModelOutputThunk], dict | None]: `(results, usage)` where
                `results` is a list of model output thunks, one per action, and
                `usage` is the aggregate token-usage dict for the batch (or `None`
                when no request reported usage).

                If Ollama returns an empty done response (`response=""`,
                `done=True`, no thinking content) for an action, that thunk
                soft-fails: it has `value=""` and `thunk.error` carries the
                `RuntimeError` describing the cause. Other actions in the
                batch are unaffected.

        Note:
            Requests are awaited with `asyncio.gather` (all-or-nothing): if any
            request raises (e.g. `ollama.ResponseError` or a connection error),
            that exception propagates to the caller and no list is returned, even
            for requests that completed successfully.
        """
        if len(actions) > 1:
            MelleaLogger.get_logger().info(
                "Ollama doesn't support batching; will attempt to process concurrently."
            )
        if tool_calls:
            MelleaLogger.get_logger().warning(
                "The completion endpoint does not support tool calling at the moment."
            )

        model_opts = self._simplify_and_merge(model_options)

        await self.do_generate_walks(list(actions))
        prompts = [self.formatter.print(action) for action in actions]

        # Ollama doesn't support "batching". There's some ability for concurrency. Use that here.
        # See https://github.com/ollama/ollama/blob/main/docs/faq.md#how-does-ollama-handle-concurrent-requests.

        # Run async so that we can make use of Ollama's concurrency.
        coroutines: list[Coroutine[Any, Any, ollama.GenerateResponse]] = []
        for prompt in prompts:
            co = self._async_client.generate(
                model=self._model_id,
                prompt=prompt,
                raw=True,
                think=model_opts.get(ModelOption.THINKING, None),
                format=format.model_json_schema() if format is not None else None,  # type: ignore
                options=self._make_backend_specific_and_remove(model_opts),
            )
            coroutines.append(co)

        # All-or-nothing: first failure raises; remaining in-flight requests
        # complete but their results are discarded.
        responses = await asyncio.gather(*coroutines)

        results = []
        date = datetime.datetime.now()
        agg_prompt = 0
        agg_completion = 0
        for i, response in enumerate(responses):
            result = None
            per_mot_usage: dict[str, Any] | None = None
            if response.done and not response.response and not response.thinking:
                # Empty done response with no thinking content. Commonly caused by the
                # Ollama model-load race (#599) but can also occur on an early stop or
                # stop-sequence hit.
                empty_err = RuntimeError(
                    f"generate_from_raw: request {i} returned an empty response from Ollama "
                    "(response='', done=True). This commonly occurs when the model is still "
                    "loading, but can also indicate an early stop or stop-sequence hit. "
                    "See https://github.com/generative-computing/mellea/issues/599 "
                    "and https://github.com/ollama/ollama/issues/16326"
                )
                MelleaLogger.get_logger().warning(str(empty_err))
                result = ModelOutputThunk(value="")
                result._error = empty_err
            else:
                n_in = response.prompt_eval_count
                n_out = response.eval_count
                if n_in is not None and n_out is not None:
                    agg_prompt += n_in
                    agg_completion += n_out
                    per_mot_usage = {
                        "prompt_tokens": n_in,
                        "completion_tokens": n_out,
                        "total_tokens": n_in + n_out,
                    }
                result = ModelOutputThunk(value=response.response)
                result.raw = RawProviderResponse(
                    provider=self._provider, response=response.model_dump()
                )
            result.generation.usage = per_mot_usage
            result.generation.model = self._model_id
            result.generation.provider = self._provider

            action = actions[i]
            result.parsed_repr = (
                action.parse(result) if isinstance(action, Component) else result.value
            )

            generate_log = GenerateLog()
            generate_log.prompt = prompts[i]
            generate_log.backend = f"ollama::{self.model_id!s}"
            generate_log.date = date
            generate_log.model_options = model_opts
            generate_log.model_output = result.value
            generate_log.extra = {
                "format": format,
                "thinking": model_opts.get(ModelOption.THINKING, None),
                "seed": model_opts.get(ModelOption.SEED, None),
            }
            generate_log.action = action
            result._generate_log = generate_log

            results.append(result)

        usage: dict[str, Any] | None = (
            {
                "prompt_tokens": agg_prompt,
                "completion_tokens": agg_completion,
                "total_tokens": agg_prompt + agg_completion,
            }
            if (agg_prompt or agg_completion)
            else None
        )
        return results, usage

    def _extract_model_tool_requests(
        self, tools: dict[str, AbstractMelleaTool], chat_response: ollama.ChatResponse
    ) -> list[ModelToolCall] | None:
        from .tools import validate_tool_arguments

        model_tool_calls: list[ModelToolCall] = []

        if chat_response.message.tool_calls:
            for tool in chat_response.message.tool_calls:
                try:
                    func = tools.get(tool.function.name)
                    if func is None:
                        MelleaLogger.get_logger().warning(
                            f"model attempted to call a non-existing function: {tool.function.name}"
                        )
                        continue  # skip this function if we can't find it.

                    args = tool.function.arguments

                    # Validate and coerce argument types
                    validated_args = validate_tool_arguments(func, args, strict=False)
                    model_tool_calls.append(
                        ModelToolCall(
                            tool.function.name,
                            func,
                            validated_args,
                            tool_call_id=getattr(tool, "id", None),
                        )
                    )
                except (KeyError, TypeError, ValueError, AttributeError) as e:
                    MelleaLogger.get_logger().warning(
                        f"Failed to extract tool call from malformed response: {e}; "
                        f"raw tool: {tool!r}"
                    )
                    continue

        if len(model_tool_calls) > 0:
            return model_tool_calls
        return None

    async def processing(
        self,
        mot: ModelOutputThunk,
        chunk: ollama.ChatResponse,
        tools: dict[str, AbstractMelleaTool],
    ):
        """Accumulate text and tool calls from a single Ollama ChatResponse chunk.

        Called for each streaming or non-streaming `ollama.ChatResponse`. Also
        extracts tool call requests inline and merges the chunk into the running
        aggregated response stored in `mot.raw.response`.

        Args:
            mot (ModelOutputThunk): The output thunk being populated.
            chunk (ollama.ChatResponse): A single chat response object from Ollama.
            tools (dict[str, AbstractMelleaTool]): Available tools, keyed by name,
                used for extracting tool call requests from the response.
        """
        if mot.thinking is None:
            mot.thinking = ""
        thinking_chunk = chunk.message.thinking
        if thinking_chunk is not None:
            mot.thinking += thinking_chunk

        if mot._underlying_value is None:
            mot._underlying_value = ""
        content_chunk = chunk.message.content
        if content_chunk is not None:
            mot._underlying_value += content_chunk

        tool_chunk = self._extract_model_tool_requests(tools, chunk)
        if tool_chunk is not None:
            # Only set tool_calls if there is one.
            if mot.tool_calls is None:
                mot.tool_calls = []

            # Extend the tool_chunk list.
            mot.tool_calls.extend(tool_chunk)

        # Ollama responses are mostly self-contained. Merge chunks immediately.
        chat_response_delta_merge(mot, chunk)

    async def post_processing(
        self,
        mot: ModelOutputThunk,
        conversation: list[dict],
        tools: dict[str, AbstractMelleaTool],
        _format,
    ):
        """Finalize the output thunk after Ollama generation completes.

        Attaches the generate log, records token usage metrics, emits telemetry,
        and cleans up the span reference.

        Args:
            mot (ModelOutputThunk): The output thunk to finalize.
            conversation (list[dict]): The chat conversation sent to the model,
                used for logging.
            tools (dict[str, AbstractMelleaTool]): Available tools, keyed by name.
            _format: The structured output format class used during generation, if any.
        """
        assert mot._call.action is not None, (
            "ModelOutputThunks should have their action assigned during generation"
        )
        assert mot._call.model_options is not None, (
            "ModelOutputThunks should have their model_opts assigned during generation"
        )

        # Generate the log for this ModelOutputThunk.
        selected_model = mot.generation.model or self._model_id
        generate_log = GenerateLog()
        generate_log.prompt = conversation
        generate_log.backend = f"ollama::{selected_model}"
        generate_log.model_options = mot._call.model_options
        generate_log.date = datetime.datetime.now()
        generate_log.model_output = mot.raw.response
        generate_log.extra = {
            "format": _format,
            "thinking": mot._call.model_options.get(ModelOption.THINKING, None),
            "tools_available": tools,
            "tools_called": mot.tool_calls,
            "seed": mot._call.model_options.get(ModelOption.SEED, None),
        }
        generate_log.action = mot._call.action
        generate_log.result = mot

        mot._generate_log = generate_log
        mot._gen.generate = None

        # Extract token counts from response
        response = mot.raw.response
        prompt_tokens = (
            getattr(response, "prompt_eval_count", None) if response else None
        )
        completion_tokens = getattr(response, "eval_count", None) if response else None

        # Populate standardized usage field (convert to OpenAI format)
        if prompt_tokens is not None and completion_tokens is not None:
            mot.generation.usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

        # Populate model and provider metadata
        mot.generation.model = selected_model
        mot.generation.provider = self._provider
        mot.raw.provider = self._provider

        # Populate response-side metadata for telemetry
        if response is not None:
            mot.generation.response_model = getattr(response, "model", None)
            if done_reason := getattr(response, "done_reason", None):
                mot.generation.finish_reasons = [done_reason]


def chat_response_delta_merge(mot: ModelOutputThunk, delta: ollama.ChatResponse):
    """Merges the individual ChatResponse chunks from a streaming response into a single ChatResponse.

    Args:
        mot: the ModelOutputThunk that the deltas are being used to populated.
        delta: the most recent ollama ChatResponse.
    """
    if mot.raw.response is None:
        mot.raw.response = delta
        return  # Return early, no need to merge.

    merged: ollama.ChatResponse = mot.raw.response
    if not merged.done:
        merged.done = delta.done
    if merged.done_reason is None:
        merged.done_reason = delta.done_reason
    if merged.total_duration is None:
        merged.total_duration = delta.total_duration
    if merged.load_duration is None:
        merged.load_duration = delta.load_duration
    if merged.prompt_eval_count is None:
        merged.prompt_eval_count = delta.prompt_eval_count
    if merged.prompt_eval_duration is None:
        merged.prompt_eval_duration = delta.prompt_eval_duration
    if merged.eval_count is None:
        merged.eval_count = delta.eval_count

    if merged.message.role == "":
        merged.message.role = delta.message.role

    if merged.message.content is None:
        merged.message.content = delta.message.content
    elif delta.message.content is not None:
        merged.message.content += delta.message.content

    if merged.message.thinking is None:
        merged.message.thinking = delta.message.thinking
    elif delta.message.thinking is not None:
        merged.message.thinking += delta.message.thinking

    if merged.message.tool_calls is None:
        merged.message.tool_calls = delta.message.tool_calls
    elif delta.message.tool_calls is not None:
        merged.message.tool_calls = [
            *merged.message.tool_calls,
            *delta.message.tool_calls,
        ]
