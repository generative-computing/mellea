# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter classes for adding fine-tuned modules to inference backends.

The primary public surface is :func:`AdapterMixin.resolve_adapter` (find or lazily
register an adapter by capability name) and :meth:`AdapterMixin._find_adapter`
(look up a registered adapter).  :class:`AdapterMixin` is mixed into backends that
support runtime adapter loading and unloading.

`Adapter` and `LocalHFAdapter` are the legacy adapter ABCs retained for
third-party backends; the composed `Adapter` dataclass in `._core` is the
current adapter surface. `get_adapter_for_intrinsic` is deprecated; prefer
`resolve_adapter`.
"""

import abc
import contextlib
import copy
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, Literal, TypeAlias, TypeVar, cast

import yaml

from ...core import Backend, MelleaLogger
from ...formatters.granite import intrinsics as intrinsics
from ...formatters.granite.intrinsics import AdapterNotFoundError
from ...formatters.granite.intrinsics.decision_spec import (
    NOUL_OPTIONS,
    DecisionSpec,
    render_question,
)
from ...formatters.granite.intrinsics.util import make_config_dict
from ...helpers.event_loop_helper import _run_async_in_thread
from ...plugins.manager import has_plugins, invoke_hook
from ...plugins.types import HookType
from ..model_options import ModelOption
from ._core import (
    Adapter as _AdapterCore,
    AdapterSchemaMismatchError,
    EmbeddedBinding,
    Identity,
    LocalFileBinding,
    PromptBinding,
    WeightsBinding,
)
from .capabilities import DECISION_CAPABILITY
from .catalog import (
    AdapterType,
    IntrinsicsCatalogEntry,
    fetch_intrinsic_metadata,
    known_intrinsic_names,
)
from .io_contracts import get_io_contract, io_contract_for


class Adapter(abc.ABC):
    """An adapter that can be added to a single backend.

    An adapter can only be registered with one backend at a time. Use
    `adapter.qualified_name` when referencing the adapter after adding it.

    Args:
        name (str): Human-readable name of the adapter.
        adapter_type (AdapterType): Enum describing the adapter type (e.g.
            `AdapterType.LORA` or `AdapterType.ALORA`).

    Attributes:
        qualified_name (str): Unique name used for loading and lookup; formed
            as `"<name>_<adapter_type.value>"`.
        backend (Backend | None): The backend this adapter has been added to,
            or `None` if not yet added.
        path (str | None): Filesystem path to the adapter weights; set when
            the adapter is added to a backend.
    """

    def __init__(self, name: str, adapter_type: AdapterType):
        """Initialize Adapter with a name and adapter type."""
        self.name = name
        self.adapter_type = adapter_type
        self.qualified_name = name + "_" + adapter_type.value
        """the name of the adapter to use when loading / looking it up"""

        self.backend: Backend | None = None
        """set when the adapter is added to a backend"""

        self.path: str | None = None
        """set when the adapter is added to a backend"""


class LocalHFAdapter(Adapter):
    """Abstract adapter subclass for locally loaded Hugging Face model backends.

    Subclasses must implement `get_local_hf_path` to return the filesystem path
    from which adapter weights should be loaded given a base model name.
    """

    @abc.abstractmethod
    def get_local_hf_path(self, base_model_name: str) -> str:
        """Return the local filesystem path from which adapter weights should be loaded.

        Args:
            base_model_name (str): The base model name; typically the last component
                of the Hugging Face model ID (e.g. `"granite-4.0-micro"`).

        Returns:
            str: Filesystem path to the adapter weights directory.
        """
        ...


T = TypeVar("T")


def _composed_adapter_key(adapter: "_AdapterCore") -> str:
    """Return the registry key for a composed `Adapter`, mirroring `qualified_name`.

    A composed `Adapter` has no `qualified_name` of its own; backends key
    their registries on this instead. For a
    LocalFile/PEFT composed adapter, this must produce the same string as
    `adapter.weights.qualified_name` (`LocalFileBinding`'s own key) so a
    backend's `_added_adapters` (keyed on the binding) and `_composed_adapters`
    (keyed on this function) agree — which holds because `Identity.adapter_type`
    is the `Literal["lora", "alora", "prompt"]` string and each
    `AdapterType` member's `.value` is the matching string. `LocalHFBackend.add_adapter`
    enforces this at registration time for a `LocalFileBinding` (see the
    `NOTE(#1516)` on the `Adapter` dataclass); a composed `Adapter` whose
    `identity.adapter_type` disagrees with its own `weights.adapter_type`
    otherwise produces two different keys instead of one.

    Args:
        adapter: The composed adapter to key.

    Returns:
        str: `"<identity.name>_<identity.adapter_type>"`.
    """
    return f"{adapter.identity.name}_{adapter.identity.adapter_type}"


_DECIDER_CONFIG_FIELDS = (
    "system_prompt",
    "state_template",
    "invocation_text",
    "instruction",
    "transformations",
)
"""Decider fields of an io.yaml, merged field-by-field with the carried config."""

_CARRIED_DECIDER_PROVENANCE = (
    "mellea-carried interim config for the decision capability, derived from "
    "the model team's reference decider implementation (2026-10-15); "
    "applies only while the published io.yaml omits the decider fields and "
    "retires silently once it carries them"
)
"""Provenance stamp for the carried decider config."""

_CARRIED_DECIDER_CONFIG: dict = {
    "system_prompt": (
        "You are a decision engine. Read the state, then answer the question "
        "by replying with exactly one option label from the list. Do not "
        "explain."
    ),
    "state_template": "State:\n{state}",
    "invocation_text": "### DECISION",
    "instruction": (
        "### DECISION\nQuestion:\n{question}\n\nOptions:\n{options_block}\n\n"
        "Reply with exactly one option label."
    ),
    "transformations": [
        {"type": "first_token", "labels": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    ],
    "parameters": {
        "max_completion_tokens": 1,
        "temperature": 0.0,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}
"""Interim augmented io.yaml content for the decision capability.

The published io.yaml of the decision capability is near-empty (decider
fields present-with-null), so mellea carries the trained prompt layout and
one-token readout contract until the model team publishes them. Applied at
one named point; `_discover_embedded_adapters`, which every composed
registration path traverses; with guardrails:

- field-by-field: for each decider field, a null published value gets the
  carried one, an equal published value is used silently, and a different
  published value wins with a WARNING naming both;
- `parameters` merge per-key, published winning;
- `response_format` is forced null for `first_token` capabilities (a
  non-null value would impose guided decoding on a one-token answer);
- provenance is stamped under the `provenance` key, naming the fields
  that came from the carried config;
- the merged config is validated (required placeholders, first_token rule);
  if invalid, the decision capability is not registered and the reason is
  surfaced through `resolve_adapter`'s error.

The golden-layout unit test (env-gated on staged artefacts) checks
message-list parity of the rendered layout with the reference
construction; it is not a numerical-parity or CI check."""


def _decider_field_equal(published: object, carried: object) -> bool:
    """Compare a decider field for equality."""
    return published == carried


def _validate_merged_decider_config(config: dict) -> str | None:
    """Validate a merged decider config; return the failure reason or None.

    The config is valid only if every field the rewriter and readout depend
    on is present and well-formed: a string `system_prompt`, a
    `state_template` containing `{state}`, an `instruction` containing
    `{question}`, `{options_block}`, and the `invocation_text` exactly once,
    and a `transformations` list with a `first_token` rule carrying labels.
    """
    system_prompt = config.get("system_prompt")
    if not isinstance(system_prompt, str) or not system_prompt:
        return (
            "merged decider config has no string system_prompt "
            f"(got {type(system_prompt).__name__})"
        )
    state_template = config.get("state_template")
    if not isinstance(state_template, str) or "{state}" not in state_template:
        return (
            "merged decider config state_template is missing the "
            f"{{state}} placeholder (got {state_template!r:.80})"
        )
    invocation_text = config.get("invocation_text")
    instruction = config.get("instruction")
    if not isinstance(instruction, str):
        return (
            "merged decider config has no string instruction "
            f"(got {type(instruction).__name__})"
        )
    for placeholder in ("{question}", "{options_block}"):
        if placeholder not in instruction:
            return (
                f"merged decider config instruction is missing the "
                f"{placeholder} placeholder"
            )
    if not isinstance(invocation_text, str) or instruction.count(invocation_text) != 1:
        return (
            f"merged decider config instruction must contain invocation_text "
            f"{invocation_text!r} exactly once (found "
            f"{instruction.count(invocation_text) if isinstance(invocation_text, str) else 0})"
        )
    transformations = config.get("transformations")
    if not isinstance(transformations, list) or not any(
        isinstance(t, dict)
        and t.get("type") == "first_token"
        and isinstance(t.get("labels"), list)
        and t["labels"]
        for t in transformations
    ):
        return (
            "merged decider config transformations must include a first_token "
            "rule with a non-empty labels list"
        )
    return None


_CARRIED_FALLBACK_LOGGED: set[tuple[str, str]] = set()
"""`(source, revision)` pairs whose fall back to the carried decider config is logged."""


def _check_decision_template_invocation(
    source: str,
    *,
    revision: str = "main",
    cache_dir: str | None = None,
    merged_invocation_text: str | None,
) -> None:
    """Log a WARNING when the checkpoint's chat template disagrees with the merged config.

    Parses the template's `adapter_map` (never renders it: the template is
    untrusted Hub content) and compares the `decision` entry's
    `invocation_text` against the merged decider config's, and its `token`
    against `adapter_index.json`'s `control_token.token`. Any mismatch,
    missing template, or parse failure logs a WARNING; the decision
    capability registers regardless, because a false positive that disabled
    registration would be worse than the mismatch it reports.

    Args:
        source: Local model directory or Hub repo ID, as passed to discovery.
        revision: Git revision (only used for Hub lookups).
        cache_dir: Cache directory (only used for Hub lookups).
        merged_invocation_text: The `invocation_text` from the merged decider
            config, or None when the merged config does not carry one.
    """
    logger = MelleaLogger.get_logger()
    if merged_invocation_text is None:
        return

    template_path: pathlib.Path | None = None
    index_path: pathlib.Path | None = None
    if pathlib.Path(source).is_dir():
        template_path = pathlib.Path(source) / "chat_template.jinja"
        index_path = pathlib.Path(source) / "adapter_index.json"
    else:
        try:
            import huggingface_hub

            template_path = pathlib.Path(
                huggingface_hub.hf_hub_download(
                    repo_id=source,
                    filename="chat_template.jinja",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            )
            index_path = pathlib.Path(
                huggingface_hub.hf_hub_download(
                    repo_id=source,
                    filename="adapter_index.json",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            )
        except Exception:
            logger.warning(
                "Could not verify the decision adapter's invocation marker: "
                "failed to fetch chat_template.jinja or adapter_index.json "
                "from %r at revision %r.",
                source,
                revision,
                exc_info=True,
            )
            template_path = None
            index_path = None

    if template_path is None or not template_path.is_file():
        logger.warning(
            "Could not verify the decision adapter's invocation marker: no "
            "chat_template.jinja found at %r. If the served template's "
            "invocation text differs from %r, decision calls will silently "
            "run on the base model.",
            source,
            merged_invocation_text,
        )
        return

    try:
        import jinja2

        template_src = template_path.read_text(encoding="utf-8")
        ast = jinja2.Environment().parse(template_src)
        adapter_map = next(
            (
                n.node.as_const()  # type: ignore[attr-defined]  # Assign.node is Expr at runtime; stubs say Node
                for n in ast.find_all(jinja2.nodes.Assign)
                if isinstance(n.target, jinja2.nodes.Name)
                and n.target.name == "adapter_map"
            ),
            None,
        )
        if not isinstance(adapter_map, dict):
            logger.warning(
                "Could not verify the decision adapter's invocation marker: "
                "chat_template.jinja at %r has no adapter_map assignment.",
                source,
            )
            return

        decision_entry = adapter_map.get("decision")
        if not isinstance(decision_entry, dict):
            logger.warning(
                "Could not verify the decision adapter's invocation marker: "
                "chat_template.jinja at %r has no 'decision' entry in its "
                "adapter_map (entries: %s).",
                source,
                sorted(adapter_map),
            )
            return

        template_invocation = decision_entry.get("invocation_text")
        if template_invocation != merged_invocation_text:
            logger.warning(
                "The checkpoint's chat template activates the decision "
                "adapter at %r, but mellea's merged config uses %r. Every "
                "decision call will silently run on the base model. Pin the "
                "checkpoint and mellea to the same revision, or report the "
                "mismatch.",
                template_invocation,
                merged_invocation_text,
            )

        if index_path is not None and index_path.is_file():
            import json as _json

            with open(index_path, encoding="utf-8") as f:
                index = _json.load(f)
            for entry in index.get("adapters", []):
                if entry.get("adapter_name") == "decision":
                    index_token = (entry.get("control_token") or {}).get("token")
                    template_token = decision_entry.get("token")
                    if index_token != template_token:
                        logger.warning(
                            "The checkpoint's chat template names control "
                            "token %r for the decision adapter, but "
                            "adapter_index.json declares %r.",
                            template_token,
                            index_token,
                        )
                    break
    except Exception:
        logger.warning(
            "Could not verify the decision adapter's invocation marker: "
            "failed to parse chat_template.jinja at %r.",
            source,
            exc_info=True,
        )


def _read_chat_template_files(
    source: str, revision: str, cache_dir: str | None
) -> tuple[pathlib.Path | None, pathlib.Path | None]:
    """Locate `chat_template.jinja` and `adapter_index.json` of a checkpoint.

    Args:
        source: Local model directory or Hub repo ID.
        revision: Git revision (Hub only).
        cache_dir: Cache directory (Hub only).

    Returns:
        `(template_path, index_path)`; each is `None` when it could not be
        fetched (a WARNING is logged for a failed Hub fetch).
    """
    if pathlib.Path(source).is_dir():
        return (
            pathlib.Path(source) / "chat_template.jinja",
            pathlib.Path(source) / "adapter_index.json",
        )
    try:
        import huggingface_hub

        return (
            pathlib.Path(
                huggingface_hub.hf_hub_download(
                    repo_id=source,
                    filename="chat_template.jinja",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            ),
            pathlib.Path(
                huggingface_hub.hf_hub_download(
                    repo_id=source,
                    filename="adapter_index.json",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            ),
        )
    except Exception:
        MelleaLogger.get_logger().warning(
            "Could not verify the decision adapter's activation: failed to "
            "fetch chat_template.jinja or adapter_index.json from %r at "
            "revision %r.",
            source,
            revision,
            exc_info=True,
        )
        return None, None


def _probe_messages(spec: DecisionSpec) -> list[dict[str, str]]:
    """A question the spec renders, for probing the chat template (as Granite Switch does)."""
    qtype = next(iter(spec.question_types))
    names = list(NOUL_OPTIONS) if qtype == "noul" else ["first", "second"]
    turns = render_question(
        spec,
        qtype=qtype,
        state="probe state",
        instructions="Is this a probe?",
        options=[(n, None) for n in names],
    )
    return [{"role": role, "content": content} for role, content in turns]


_TEMPLATE_PROBE_TIMEOUT_S = 10.0
"""Wall-clock bound on rendering a checkpoint's chat template for the activation probe."""

_TEMPLATE_PROBE_MAX_CHARS = 1_000_000
"""Most characters one probe render may produce."""

_TEMPLATE_PROBE_SCRIPT = r"""
import json, sys, time
import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

request = json.load(sys.stdin)


class GenerationTag(Extension):
    # transformers' `{% generation %}` tag: the body renders as written.
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(
            self.call_method("_render", []), [], [], body
        ).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


env = ImmutableSandboxedEnvironment(
    trim_blocks=True,
    lstrip_blocks=True,
    extensions=[jinja2.ext.loopcontrols, GenerationTag],
)
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
template = env.from_string(request["template"])
out = {}
for key, add_generation_prompt in (("full", True), ("inside", False)):
    pieces, size = [], 0
    for piece in template.generate(
        messages=request["messages"],
        add_generation_prompt=add_generation_prompt,
        adapter_name=request["adapter_name"],
        enable_thinking=False,
        bos_token="",
        eos_token="",
    ):
        size += len(piece)
        if size > request["max_chars"]:
            raise RuntimeError("the render exceeds %d characters" % request["max_chars"])
        pieces.append(piece)
    out[key] = "".join(pieces)
json.dump(out, sys.stdout)
"""
"""Renders the probe in a child interpreter: the template is untrusted Hub content,
so a hostile one can only burn the child's time, which the parent bounds."""


def _probe_environment(
    *, windows: bool = sys.platform == "win32", environ: Mapping[str, str] = os.environ
) -> dict[str, str]:
    """Environment for the template probe's child: nothing inherited but what Python needs.

    The template is untrusted Hub content, so the child sees no secrets.

    Args:
        windows: Whether the child runs on Windows, which needs `SYSTEMROOT` to start.
        environ: The environment to take it from.

    Returns:
        The child's environment, empty on other platforms.
    """
    if windows and "SYSTEMROOT" in environ:
        return {"SYSTEMROOT": environ["SYSTEMROOT"]}
    return {}


def _render_chat_template(
    template_source: str, messages: list[dict[str, str]]
) -> tuple[str, str]:
    """Render a chat template with and without the generation prompt, bounded.

    Renders like `transformers` does (immutable sandbox, `loopcontrols` and the
    `{% generation %}` tag), with the decision adapter named, in a child
    interpreter limited to `_TEMPLATE_PROBE_TIMEOUT_S` seconds and
    `_TEMPLATE_PROBE_MAX_CHARS` characters per render.

    Args:
        template_source: The chat template text.
        messages: The probe question's turns.

    Returns:
        `(full, inside)`: the render with the generation prompt, and without.

    Raises:
        RuntimeError: When the template cannot be rendered within the bounds,
            when the child interpreter cannot be started (including a frozen
            application, whose `sys.executable` would relaunch the application),
            with the reason.
    """
    if getattr(sys, "frozen", False):
        raise RuntimeError(
            "this is a frozen application, whose interpreter cannot run the probe"
        )
    request = json.dumps(
        {
            "template": template_source,
            "messages": messages,
            "adapter_name": DECISION_CAPABILITY,
            "max_chars": _TEMPLATE_PROBE_MAX_CHARS,
        }
    )
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _TEMPLATE_PROBE_SCRIPT],
            input=request,
            capture_output=True,
            text=True,
            timeout=_TEMPLATE_PROBE_TIMEOUT_S,
            env=_probe_environment(),
        )
    except (OSError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"the probe interpreter {sys.executable!r} could not be started ({e})"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"rendering took longer than {_TEMPLATE_PROBE_TIMEOUT_S:g} seconds"
        ) from e
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"exit code {done.returncode}")
    rendered = json.loads(done.stdout)
    return rendered["full"], rendered["inside"]


def _check_decision_spec_activation(
    source: str,
    spec: DecisionSpec,
    *,
    revision: str = "main",
    cache_dir: str | None = None,
) -> None:
    """Log a WARNING when the chat template would not activate the decision adapter.

    Mirrors Granite Switch's `check_activation`: a probe question rendered from
    the spec goes through the checkpoint's chat template with the adapter
    named, and the adapter's control token must appear exactly once; for a
    marker-activated adapter it must also sit inside the conversation, not
    only in the generation prompt. That one rule covers marker, start and
    generation placements, including a header-triggered or Shadow Residual
    adapter. If the template cannot be rendered here, the `adapter_map` entry
    is checked instead (present, token equal to `adapter_index.json`'s, and for a
    marker adapter the same invocation text) and a WARNING says so. The
    decision capability registers regardless: a false positive that disabled
    registration would be worse than the mismatch it reports.

    Args:
        source: Local model directory or Hub repo ID, as passed to discovery.
        spec: The checkpoint's decision spec.
        revision: Git revision (only used for Hub lookups).
        cache_dir: Cache directory (only used for Hub lookups).
    """
    logger = MelleaLogger.get_logger()
    template_path, index_path = _read_chat_template_files(source, revision, cache_dir)
    if template_path is None:
        return
    if not template_path.is_file():
        logger.warning(
            "Could not verify that the chat template activates the decision "
            "adapter: no chat_template.jinja found at %r. If it does not, "
            "decision calls will silently run on the base model.",
            source,
        )
        return

    control_token = f"<|{DECISION_CAPABILITY}|>"
    if index_path is not None and index_path.is_file():
        with open(index_path, encoding="utf-8") as f:
            for entry in json.load(f).get("adapters", []):
                if entry.get("adapter_name") == DECISION_CAPABILITY:
                    control_token = (entry.get("control_token") or {}).get(
                        "token", control_token
                    )
    template_source = template_path.read_text(encoding="utf-8")
    try:
        messages = _probe_messages(spec)
        full, inside = _render_chat_template(template_source, messages)
    except (RuntimeError, ValueError, KeyError) as e:
        logger.warning(
            "Could not render the chat template at %r to verify that it "
            "activates the decision adapter (%s); checking its adapter_map "
            "entry only.",
            source,
            e,
        )
        _check_adapter_map_entry(template_source, source, spec, control_token)
        return

    placed = full.count(control_token)
    if placed != 1:
        logger.warning(
            "A probe question for the decision adapter renders %d %s control "
            "tokens through the checkpoint's chat template, not one. Every "
            "decision call will silently run on the base model. Pin the "
            "checkpoint and mellea to the same revision, or report the "
            "mismatch.",
            placed,
            control_token,
        )
    elif spec.activation == "marker" and not _inside_conversation(
        inside, control_token
    ):
        logger.warning(
            "The decision adapter's %s control token is not inside the probe "
            "question's turns: the template does not place it at the marker %r. "
            "Every decision call will silently run on the base model.",
            control_token,
            spec.invocation_marker,
        )


def _inside_conversation(rendered: str, control_token: str) -> bool:
    """Whether `control_token` is in `rendered` other than as its final token.

    Granite Switch's `check_activation` looks for the control token in
    `ids[:-1]` of the render without a generation prompt: a fallback
    placement can land as the very last token, which is outside the question.

    Args:
        rendered: The render without the generation prompt.
        control_token: The adapter's control token.
    """
    if rendered.endswith(control_token):
        rendered = rendered[: -len(control_token)]
    return control_token in rendered


def _check_adapter_map_entry(
    template_source: str, source: str, spec: DecisionSpec, control_token: str
) -> None:
    """Static fallback of `_check_decision_spec_activation`: read the `adapter_map` entry.

    Args:
        template_source: The chat template text (parsed, never rendered).
        source: Checkpoint location, for messages.
        spec: The checkpoint's decision spec.
        control_token: The control token `adapter_index.json` declares.
    """
    logger = MelleaLogger.get_logger()
    try:
        import jinja2

        ast = jinja2.Environment().parse(template_source)
        adapter_map = next(
            (
                n.node.as_const()  # type: ignore[attr-defined]  # Assign.node is Expr at runtime; stubs say Node
                for n in ast.find_all(jinja2.nodes.Assign)
                if isinstance(n.target, jinja2.nodes.Name)
                and n.target.name == "adapter_map"
            ),
            None,
        )
    except Exception as e:
        logger.warning(
            "Could not parse the chat template at %r (%s: %s), so the decision "
            "adapter's activation is unverified.",
            source,
            type(e).__name__,
            e,
        )
        return
    entry = (
        adapter_map.get(DECISION_CAPABILITY) if isinstance(adapter_map, dict) else None
    )
    if not isinstance(entry, dict):
        logger.warning(
            "The chat template at %r has no %r entry in its adapter_map. Every "
            "decision call will silently run on the base model.",
            source,
            DECISION_CAPABILITY,
        )
    elif entry.get("token") != control_token:
        logger.warning(
            "The chat template names control token %r for the decision "
            "adapter, but adapter_index.json declares %r. Every decision call "
            "will silently run on the base model.",
            entry.get("token"),
            control_token,
        )
    elif (
        spec.invocation_marker
        and entry.get("invocation_text") != spec.invocation_marker
    ):
        logger.warning(
            "The chat template activates the decision adapter at %r, but its "
            "spec's marker is %r. Every decision call will silently run on the "
            "base model.",
            entry.get("invocation_text"),
            spec.invocation_marker,
        )


def _merge_decider_parameters(
    name: str, config: dict
) -> tuple[dict | None, str | None]:
    """Merge the carried request parameters under a decision config's published ones.

    Published values win per key, `extra_body` included (merged per key too).

    Args:
        name (str): Adapter function name, for the log message.
        config (dict): Parsed io.yaml configuration for that adapter.

    Returns:
        tuple[dict | None, str | None]: The merged parameters and None, or None
        and the reason when the published `extra_body` is malformed.
    """
    logger = MelleaLogger.get_logger()
    carried = _CARRIED_DECIDER_CONFIG
    published_parameters = config.get("parameters") or {}
    merged_parameters = {**carried["parameters"], **published_parameters}
    # `extra_body` is a nested dict: a shallow merge would let a published
    # `extra_body` replace the carried one wholesale and silently drop
    # `chat_template_kwargs.enable_thinking`. Published wins per key.
    published_extra_body = published_parameters.get("extra_body")
    if published_extra_body is None:
        # An explicit `extra_body: null` means "nothing published", not "clear
        # the carried pin": the flat merge above would otherwise store None.
        merged_parameters["extra_body"] = copy.deepcopy(
            carried["parameters"]["extra_body"]
        )
    elif isinstance(published_extra_body, dict):
        try:
            merged_parameters["extra_body"] = ModelOption.merge_extra_body(
                copy.deepcopy(carried["parameters"]["extra_body"]), published_extra_body
            )
        except TypeError as exc:
            reason = f"published parameters.extra_body is malformed: {exc}"
            logger.error(
                "Adapter function '%s' (decision capability) not registered: "
                "%s. Other adapters from this source are unaffected.",
                name,
                reason,
            )
            return None, reason
    else:
        reason = (
            "published parameters.extra_body must be a mapping, got "
            f"{type(published_extra_body).__name__}"
        )
        logger.error(
            "Adapter function '%s' (decision capability) not registered: %s. "
            "Other adapters from this source are unaffected.",
            name,
            reason,
        )
        return None, reason
    return merged_parameters, None


def _apply_carried_decider_config(
    name: str, config: dict
) -> tuple[dict | None, str | None]:
    """Merge the carried decider config into a discovered io.yaml config, field by field.

    For each decider field: a null published value gets the carried one, an
    equal published value is used silently, and a different published value
    wins with a WARNING naming both. The merged config is then validated;
    if invalid, returns (None, reason) so the caller can skip the
    capability and surface the specific reason to the caller's error.

    Args:
        name (str): Adapter function name from the model's adapter index.
        config (dict): Parsed io.yaml configuration for that adapter.

    Returns:
        tuple[dict | None, str | None]: The configuration to register and
        None, or None and the skip reason when the merged config is
        invalid. The input config and None, unchanged, for any capability
        other than the decision capability.
    """
    if name != DECISION_CAPABILITY:
        return config, None

    logger = MelleaLogger.get_logger()
    merged = dict(config)
    # Deep-copy the carried fields: the merged config travels to backends
    # and rewriters as per-adapter state, and sharing mutable structure
    # with the module-level constant would let one adapter's consumers
    # corrupt every other's.
    carried = copy.deepcopy(_CARRIED_DECIDER_CONFIG)
    carried_fields_used: list[str] = []
    for field in _DECIDER_CONFIG_FIELDS:
        published_value = config.get(field)
        if published_value is None:
            merged[field] = carried[field]
            carried_fields_used.append(field)
        elif not _decider_field_equal(published_value, carried[field]):
            logger.warning(
                "Published io.yaml for adapter function '%s' field '%s' "
                "differs from mellea's carried decider config; the published "
                "value wins. Published: %r; carried: %r.",
                name,
                field,
                published_value,
                carried[field],
            )

    merged_parameters, parameters_reason = _merge_decider_parameters(name, config)
    if merged_parameters is None:
        assert parameters_reason is not None
        return None, parameters_reason
    merged["parameters"] = merged_parameters
    if carried_fields_used:
        merged["provenance"] = (
            f"{_CARRIED_DECIDER_PROVENANCE}; carried fields applied: "
            f"{sorted(carried_fields_used)}"
        )

    # A one-token readout must never be constrained by guided decoding.
    transformations = merged.get("transformations")
    if isinstance(transformations, list) and any(
        isinstance(t, dict) and t.get("type") == "first_token" for t in transformations
    ):
        merged["response_format"] = None

    invalid_reason = _validate_merged_decider_config(merged)
    if invalid_reason is not None:
        logger.error(
            "Adapter function '%s' (decision capability) not registered: %s. "
            "Other adapters from this source are unaffected.",
            name,
            invalid_reason,
        )
        return None, invalid_reason
    return merged, None


def _apply_decision_spec(config: dict, spec: DecisionSpec) -> dict:
    """Build the decision capability's config from its checkpoint `decision_specs` entry.

    The prompt layout, label pool and activation marker come from the spec; the
    request parameters (one token, greedy, no thinking) are the carried ones
    under the published `parameters`. A published `decision:` block (the
    unresolved form of the spec) is dropped: `config.json` holds the resolved
    one. The carried decider fields do not apply and are not validated.

    Args:
        config (dict): Parsed io.yaml configuration of the decision adapter.
        spec (DecisionSpec): The adapter's entry from the checkpoint's
            `decision_specs`.

    Returns:
        dict: The configuration to register. Its `invocation_text` is the
        spec's marker, or `None` for an adapter the chat template activates
        from the role header, which then has no marker to check.

    Raises:
        ValueError: When the published `parameters.extra_body` is malformed.
    """
    merged = {k: v for k, v in config.items() if k != "decision"}
    published = [f for f in _DECIDER_CONFIG_FIELDS if config.get(f) is not None]
    if published:
        MelleaLogger.get_logger().warning(
            "Published io.yaml fields %s for the decision adapter are ignored: "
            "the checkpoint's decision_specs define the prompt.",
            published,
        )
    parameters, reason = _merge_decider_parameters(DECISION_CAPABILITY, config)
    if parameters is None:
        raise ValueError(f"decision adapter parameters: {reason}")
    merged.update(
        system_prompt=None,
        state_template=None,
        instruction=None,
        transformations=[{"type": "first_token", "labels": spec.label_pool}],
        # A one-token readout must never be constrained by guided decoding.
        response_format=None,
        parameters=parameters,
        invocation_text=spec.invocation_marker or None,
        decision_spec=spec.model_dump(),
        provenance="prompt layout from the checkpoint's config.json decision_specs",
    )
    return merged


def _checkpoint_decision_spec(
    source: str, *, revision: str, cache_dir: str | None
) -> tuple[DecisionSpec | None, str | None]:
    """Read the decision adapter's `decision_specs` entry from a checkpoint's config.json.

    Args:
        source: Local model directory or Hub repo ID, as passed to discovery.
        revision: Git revision (only used for Hub lookups).
        cache_dir: Cache directory (only used for Hub lookups).

    Returns:
        `(spec, None)`, or `(None, reason)` when the checkpoint has no
        `config.json` or no `decision_specs` entry for the decision capability
        (an older checkpoint, which keeps the carried decider config).

    Raises:
        ValueError: When the entry is present but not a valid spec.
    """
    if pathlib.Path(source).is_dir():
        path = pathlib.Path(source) / "config.json"
        if not path.is_file():
            return None, "the checkpoint has no config.json"
    else:
        import huggingface_hub
        from huggingface_hub.errors import EntryNotFoundError

        try:
            path = pathlib.Path(
                huggingface_hub.hf_hub_download(
                    repo_id=source,
                    filename="config.json",
                    revision=revision,
                    cache_dir=cache_dir,
                )
            )
        except EntryNotFoundError:
            return None, "the checkpoint has no config.json"
    with open(path, encoding="utf-8") as f:
        checkpoint_config = json.load(f)
    specs = checkpoint_config.get("decision_specs") or {}
    if not specs:
        return None, "its config.json has no decision_specs"
    if DECISION_CAPABILITY not in specs:
        return None, (
            f"its config.json has no decision_specs entry for "
            f"{DECISION_CAPABILITY!r} (it has {sorted(specs)})"
        )
    try:
        return DecisionSpec.model_validate(specs[DECISION_CAPABILITY]), None
    except ValueError as e:
        raise ValueError(
            f"decision_specs[{DECISION_CAPABILITY!r}] in the config.json of "
            f"{source!r} is not a valid decision spec: {e}"
        ) from e


def _io_config_root(model_path: pathlib.Path) -> pathlib.Path:
    """Directory an `io_config` file must resolve inside.

    Normally the model directory itself, so a symlink cannot point outside it.
    A Hugging Face cache snapshot (`<repo>/snapshots/<revision>/`) is the
    exception: every file in it is a symlink into the sibling `<repo>/blobs/`
    directory, so the allowed root is the repo's cache directory. Only that
    exact layout is widened: the parent must be named `snapshots` and a
    `blobs` directory must sit beside it. This matches the root the hub-id
    download path already allows.

    Args:
        model_path: The model directory passed by the caller.

    Returns:
        The resolved directory that `io_config` files must stay within.
    """
    resolved = model_path.resolve()
    repo_cache = resolved.parent.parent
    if resolved.parent.name == "snapshots" and (repo_cache / "blobs").is_dir():
        return repo_cache
    return resolved


def _embedded_adapter_from_entry(
    intrinsic_name: str, technology: str, config: dict | None = None
) -> "_AdapterCore":
    """Build a composed embedded `Adapter` from one `adapter_index.json` entry.

    Args:
        intrinsic_name (str): Adapter function name from the index entry
            (e.g. `"answerability"`).
        technology (str): Adapter technology in the switch model: `"lora"`,
            `"alora"`, or `"probe"` (a classifier head that answers with one
            label token, registered as LoRA). Determines the
            `Identity.adapter_type`. A probe slot must carry its own adapter
            function name (conventionally `<name>_probe`): the output contract
            is keyed by name, so reusing a generative capability's name would
            apply that capability's schema to the one-token readout.
        config (dict | None): The adapter's parsed io.yaml configuration, used
            to select the right I/O contract (e.g. `_TextContract` when the
            io.yaml declares `output: {type: text}`).

    Returns:
        _AdapterCore: A composed `Adapter` whose `weights` is an
            `EmbeddedBinding` (activation runs through the served model's chat
            template), carrying the declared I/O contract for `intrinsic_name`.

    Raises:
        ValueError: If `technology` is not `"lora"`, `"alora"`, or `"probe"`.
    """
    if technology not in _EMBEDDED_TECHNOLOGIES:
        raise ValueError(
            "technology must be one of "
            f"{sorted(_EMBEDDED_TECHNOLOGIES)}, got '{technology}'"
        )
    adapter_type = "lora" if technology == "probe" else technology
    capability = intrinsic_name
    if intrinsic_name in known_intrinsic_names():
        capability = fetch_intrinsic_metadata(intrinsic_name).effective_capability
    return _AdapterCore(
        identity=Identity(
            name=intrinsic_name,
            adapter_type=cast(Literal["lora", "alora"], adapter_type),
            capability=capability,
        ),
        io_contract=io_contract_for(intrinsic_name, config),
        weights=EmbeddedBinding(),
    )


def _embedded_adapters_from_model_directory(
    model_path: str | pathlib.Path, intrinsic_name: str | None = None
) -> list[tuple["_AdapterCore", dict]]:
    """Load composed embedded adapters from a Granite Switch model directory.

    Reads `adapter_index.json` and the corresponding `io_configs/*/io.yaml`
    files from the model directory, returning one composed `Adapter` (paired
    with its raw `io.yaml` config) per index entry.

    Args:
        model_path (str | pathlib.Path): Path to a Granite Switch model
            directory that contains `adapter_index.json` and `io_configs/`.
        intrinsic_name (str | None): If provided, only load the adapter
            matching this adapter function name. `None` loads all adapters.

    Returns:
        list[tuple[_AdapterCore, dict]]: One `(adapter, io_yaml_config)` pair
            per entry in the index.

    Raises:
        FileNotFoundError: If `adapter_index.json` is missing.
        ValueError: If an `io.yaml` file listed in the index cannot be found,
            if an `io_config` path escapes the model directory, or if no
            adapters are found. Entries with an unsupported `technology` (e.g.
            `"sr"`) are skipped with a warning so the remaining adapters still
            load; when nothing loads, the error names the skipped entries.
    """
    import json as _json

    model_path = pathlib.Path(model_path)
    index_path = model_path / "adapter_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"No adapter_index.json found at {index_path}")

    with open(index_path, encoding="utf-8") as f:
        index = _json.load(f)

    # The directory an `io_config` must resolve inside: normally `model_path`
    # itself, widened to the repo cache only for a Hugging Face cache snapshot
    # (`<repo>/snapshots/<rev>/`), whose files are symlinks into the sibling
    # `<repo>/blobs/`. See `_io_config_root`.
    allowed_root = _io_config_root(model_path)

    adapters: list[tuple[_AdapterCore, dict]] = []
    skipped: dict[str, str] = {}
    for entry in index.get("adapters", []):
        entry_name = entry.get("adapter_name")
        if entry_name is None:
            continue
        if intrinsic_name is not None and entry_name != intrinsic_name:
            continue
        technology = entry.get("technology", "lora")
        if not _is_supported_embedded_technology(technology):
            # Skip unsupported slots before reading an io.yaml they may not publish,
            # and before the io_config check below so an entry that omits it is
            # still reported by technology rather than silently dropped.
            skipped[entry_name] = (
                f"technology {technology!r} is not supported "
                f"(supported: {sorted(_EMBEDDED_TECHNOLOGIES)})"
            )
            MelleaLogger.get_logger().warning(
                "Skipping embedded adapter function %r: %s.",
                entry_name,
                skipped[entry_name],
            )
            continue

        io_config_rel = entry.get("io_config")
        if io_config_rel is None:
            continue

        io_config_path = model_path / io_config_rel
        try:
            io_config_path = io_config_path.resolve(strict=True)
        except (FileNotFoundError, OSError):
            raise ValueError(
                f"io.yaml for adapter function '{entry_name}' "
                f"not found at {model_path / io_config_rel}"
            )
        if not io_config_path.is_relative_to(allowed_root):
            raise ValueError(
                f"io_config path for adapter function '{entry_name}' "
                f"escapes the model directory: {io_config_path}"
            )

        with open(io_config_path, encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        adapter = _embedded_adapter_from_entry(entry_name, technology, config_dict)
        adapters.append((adapter, config_dict))

    if not adapters:
        raise _NoEmbeddedAdaptersError(model_path, intrinsic_name, skipped)

    return adapters


class _NoEmbeddedAdaptersError(ValueError):
    """No registrable adapter in a Granite Switch index, naming any skipped entries.

    Carries its parts so `_embedded_adapters_from_hub` can restate the message
    against the repo ID instead of the materialised cache path.

    Args:
        location (str | pathlib.Path): Model directory or Hub repo ID searched.
        intrinsic_name (str | None): The adapter function requested, if any.
        skipped (dict[str, str]): Skipped entry names mapped to their reasons.
    """

    def __init__(
        self,
        location: str | pathlib.Path,
        intrinsic_name: str | None,
        skipped: dict[str, str],
    ) -> None:
        """Build the message from the searched location and skipped entries."""
        self.intrinsic_name = intrinsic_name
        self.skipped = skipped
        if intrinsic_name is not None:
            message = (
                f"No adapter found for adapter function '{intrinsic_name}' "
                f"in {location}"
            )
            if intrinsic_name in skipped:
                message += f": {skipped[intrinsic_name]}"
        elif skipped:
            details = "; ".join(f"{name!r}: {why}" for name, why in skipped.items())
            message = (
                f"No adapters found in {location}; skipped unsupported "
                f"entries: {details}"
            )
        else:
            message = f"No adapters found in {location}"
        super().__init__(message)


def _embedded_adapters_from_hub(
    repo_id: str,
    revision: str = "main",
    cache_dir: str | None = None,
    intrinsic_name: str | None = None,
) -> list[tuple["_AdapterCore", dict]]:
    """Load composed embedded adapters from a Granite Switch model on the Hub.

    Downloads `adapter_index.json` and the `io_configs/` directory into a
    persistent self-contained local directory, then delegates to
    `_embedded_adapters_from_model_directory`.

    `huggingface_hub.snapshot_download`'s default cache-backed snapshot
    directory populates `io_configs/` with symlinks that resolve into a
    sibling `blobs/` directory *outside* the snapshot root. That breaks the
    contract `_embedded_adapters_from_model_directory` expects (a
    self-contained model directory) and trips its path-escape check. To satisfy
    that contract, the downloaded snapshot is materialised under the Hugging
    Face cache into a self-contained directory keyed by its immutable revision,
    so `io_configs/` contains real files rather than symlinks escaping the
    directory. This preserves standard Hugging Face Hub cache reuse and offline
    loading while preventing stale files from a mutable revision.

    Args:
        repo_id (str): Hugging Face Hub repository ID
            (e.g. `"ibm-granite/granite-switch-micro"`).
        revision (str): Git revision to download from.
        cache_dir (str | None): Local cache directory; `None` for the default.
        intrinsic_name (str | None): If provided, only load the adapter
            matching this adapter function name. `None` loads all adapters.

    Returns:
        list[tuple[_AdapterCore, dict]]: One `(adapter, io_yaml_config)` pair
            per entry in the index.

    Raises:
        ImportError: If `huggingface_hub` is not installed.
        PermissionError: If the repository is private or gated and the current
            Hugging Face credentials do not grant access.
        FileNotFoundError: If the downloaded snapshot has no
            `adapter_index.json` (wrong repo/revision, not a Granite Switch
            model, or a stale cache).
        ValueError: If no adapters are found (delegated from
            `_embedded_adapters_from_model_directory`).
    """
    try:
        import huggingface_hub
        from huggingface_hub.constants import HF_HUB_CACHE
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required to download embedded adapter configs from "
            'Hugging Face Hub. Please install it with: pip install "mellea[switch]"'
        ) from e

    try:
        snapshot_root = pathlib.Path(
            huggingface_hub.snapshot_download(
                repo_id=repo_id,
                allow_patterns=["adapter_index.json", "io_configs/**"],
                cache_dir=cache_dir,
                revision=revision,
            )
        )
    except (GatedRepoError, RepositoryNotFoundError) as e:
        auth_hint = (
            f"Could not access '{repo_id}' on Hugging Face Hub. If this is a "
            "private or gated repository, authenticate first (run "
            "`hf auth login` or set the HF_TOKEN environment variable) "
            "and confirm your account has been granted access to the repository. "
            "Otherwise, the repository ID may be misspelled."
        )
        raise PermissionError(auth_hint) from e

    cache_root = pathlib.Path(cache_dir or HF_HUB_CACHE)
    cache_key = hashlib.sha256(f"{repo_id}\0{snapshot_root.name}".encode()).hexdigest()
    local_root = cache_root / "mellea" / "embedded-adapter-configs" / cache_key

    try:
        # Validate the cache by content, not just directory existence: a
        # prior run that crashed or lost a `temporary_dir.replace()` race
        # (see below) can leave `local_root` as a directory missing
        # `adapter_index.json`, which `is_dir()` alone would trust forever.
        if not (local_root / "adapter_index.json").is_file():
            local_root.parent.mkdir(parents=True, exist_ok=True)
            if local_root.is_dir():
                # Invalid leftover from a prior partial run -- clear it so
                # `temporary_dir.replace(local_root)` below doesn't fail
                # trying to rename onto a non-empty stale directory.
                shutil.rmtree(local_root)
            temporary_dir = pathlib.Path(
                tempfile.mkdtemp(dir=local_root.parent, prefix=f"{cache_key}-")
            )
            try:
                import json as _json

                index_path = snapshot_root / "adapter_index.json"
                with open(index_path, encoding="utf-8") as f:
                    index = _json.load(f)
                shutil.copyfile(index_path, temporary_dir / "adapter_index.json")

                snapshot_cache_root = snapshot_root.parent.parent.resolve()
                for entry in index.get("adapters", []):
                    io_config_rel = entry.get("io_config")
                    if io_config_rel is None:
                        continue
                    if not _is_supported_embedded_technology(
                        entry.get("technology", "lora")
                    ):
                        # `_embedded_adapters_from_model_directory` skips these
                        # too, possibly before an absent io.yaml would be read.
                        continue
                    io_config_path = (snapshot_root / io_config_rel).resolve(
                        strict=True
                    )
                    if not io_config_path.is_relative_to(snapshot_cache_root):
                        raise ValueError(
                            f"io_config path '{io_config_rel}' escapes "
                            "the downloaded Hugging Face snapshot"
                        )
                    destination = temporary_dir / io_config_rel
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(io_config_path, destination)

                adapters = _embedded_adapters_from_model_directory(
                    temporary_dir, intrinsic_name=intrinsic_name
                )
                try:
                    temporary_dir.replace(local_root)
                except OSError:
                    if not local_root.is_dir():
                        raise
                else:
                    return adapters
            finally:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)

        return _embedded_adapters_from_model_directory(
            local_root, intrinsic_name=intrinsic_name
        )
    except FileNotFoundError as e:
        # snapshot_download succeeded but the index is absent: wrong
        # repo/revision, a repo that isn't a Granite Switch model, or a
        # stale cache. Replace the cryptic snapshot-cache path with a
        # repo-scoped message that names authentication as one possible
        # cause without asserting it.
        raise FileNotFoundError(
            f"adapter_index.json was not found in the downloaded snapshot of "
            f"'{repo_id}'. Verify it is a Granite Switch model and that the "
            f"revision '{revision}' is correct; if the repository is private "
            "or gated, confirm you are authenticated (run "
            "`hf auth login` or set the HF_TOKEN environment variable)."
        ) from e
    except _NoEmbeddedAdaptersError as e:
        raise _NoEmbeddedAdaptersError(repo_id, e.intrinsic_name, e.skipped) from e
    except ValueError as e:
        # Restate the location against the repo ID, keeping the reason (e.g. a
        # missing io.yaml or a path that escapes the snapshot) rather than
        # discarding it: the index may list the slot even when loading fails.
        reason = str(e)
        if intrinsic_name is not None:
            raise ValueError(
                f"No adapter found for adapter function '{intrinsic_name}' "
                f"in {repo_id}: {reason}"
            ) from e
        raise ValueError(f"No adapters found in {repo_id}: {reason}") from e


def _embedded_adapters_from_source(
    source: str,
    revision: str = "main",
    cache_dir: str | None = None,
    intrinsic_name: str | None = None,
) -> list[tuple["_AdapterCore", dict]]:
    """Load composed embedded adapters from a local directory or Hugging Face Hub.

    Automatically detects whether `source` is a local filesystem path or a
    Hugging Face Hub repo ID, and delegates accordingly.

    Args:
        source (str): Local path to a model directory, or a Hugging Face Hub
            repo ID (e.g. `"ibm-granite/granite-switch-micro"`).
        revision (str): Git revision (only used for Hub downloads).
        cache_dir (str | None): Cache directory (only used for Hub downloads).
        intrinsic_name (str | None): If provided, only load the adapter
            matching this adapter function name. `None` loads all adapters.

    Returns:
        list[tuple[_AdapterCore, dict]]: One `(adapter, io_yaml_config)` pair
            per entry in the index.
    """
    if pathlib.Path(source).is_dir():
        return _embedded_adapters_from_model_directory(
            source, intrinsic_name=intrinsic_name
        )
    return _embedded_adapters_from_hub(
        source, revision=revision, cache_dir=cache_dir, intrinsic_name=intrinsic_name
    )


_TRAINED_TYPE_PREFERENCE = (AdapterType.ALORA, AdapterType.LORA)


def _dedupe_embedded_adapters(
    discovered: list[tuple["_AdapterCore", dict]],
) -> list[tuple["_AdapterCore", dict]]:
    """Keep one discovered embedded adapter per capability, ranked by `_TRAINED_TYPE_PREFERENCE`."""
    by_capability: dict[str, tuple[_AdapterCore, dict]] = {}
    for adapter, config in sorted(
        discovered,
        key=lambda e: _TRAINED_TYPE_PREFERENCE.index(
            AdapterType(e[0].identity.adapter_type)
        ),
    ):
        capability = adapter.identity.capability or adapter.identity.name
        if capability in by_capability:
            MelleaLogger.get_logger().warning(
                f"Embedded adapter index lists more than one adapter for "
                f"{capability!r}; using "
                f"{_composed_adapter_key(by_capability[capability][0])!r} and "
                f"skipping {_composed_adapter_key(adapter)!r}."
            )
            continue
        by_capability[capability] = (adapter, config)
    return list(by_capability.values())


def _discover_embedded_adapters(
    source: str,
    *,
    revision: str = "main",
    cache_dir: str | None = None,
    intrinsic_name: str | None = None,
) -> tuple[list[tuple["_AdapterCore", dict]], dict[str, str]]:
    """Discover embedded adapter functions from a Granite Switch source.

    Keyword-only entry point both backends import. Loads composed `Adapter`
    instances (paired with their raw `io.yaml` config) via
    `_embedded_adapters_from_source`, then applies the carried decider config
    for the decision capability: each discovered entry is merged field-by-field
    against mellea's carried decider defaults, an entry whose merged config is
    invalid is dropped and reported in `skip_reasons`, and the decision
    capability's merged `invocation_text` is checked against the served chat
    template (a WARNING, never a failure, on mismatch).

    A checkpoint whose `config.json` carries `decision_specs` for the decision
    capability replaces the carried config: the prompt is built from the spec
    (see `_apply_decision_spec`), and `_check_decision_spec_activation` probes the
    checkpoint's chat template (a WARNING when the adapter would not activate,
    whatever its activation: marker, start, or generation, including a
    header-triggered adapter). A checkpoint without a spec logs once, at INFO,
    that the carried config is used and why.

    The raw parsed `io.yaml` config is returned alongside each adapter because
    a composed `Adapter` has no field for it and it cannot be cheaply
    re-derived later — callers that need it at generation time (see
    `LocalHFBackend`/`OpenAIBackend`'s `_generate_from_intrinsic`) must cache
    it themselves, keyed by `_composed_adapter_key`.

    Args:
        source (str): Local path to a model directory, or a Hugging Face Hub
            repo ID (e.g. `"ibm-granite/granite-switch-micro"`).
        revision (str): Git revision (only used for Hub downloads).
        cache_dir (str | None): Cache directory (only used for Hub downloads).
        intrinsic_name (str | None): If provided, only load the adapter
            matching this adapter function name. `None` loads all adapters.

    Returns:
        tuple[list[tuple[_AdapterCore, dict]], dict[str, str]]: One
            `(adapter, io_yaml_config)` pair per registrable entry in the
            index, plus a dict mapping skipped adapter names to their skip
            reasons (currently only an invalid merged decider config).
    """
    discovered = _embedded_adapters_from_source(
        source, revision=revision, cache_dir=cache_dir, intrinsic_name=intrinsic_name
    )
    results: list[tuple[_AdapterCore, dict]] = []
    skip_reasons: dict[str, str] = {}
    merged_invocation_text: str | None = None
    decision_spec: DecisionSpec | None = None
    if any(a.identity.name == DECISION_CAPABILITY for a, _ in discovered):
        decision_spec, fallback_reason = _checkpoint_decision_spec(
            source, revision=revision, cache_dir=cache_dir
        )
        if decision_spec is None and (source, revision) not in _CARRIED_FALLBACK_LOGGED:
            _CARRIED_FALLBACK_LOGGED.add((source, revision))
            MelleaLogger.get_logger().info(
                "Using mellea's carried decider config for the decision adapter "
                "of %r: %s.",
                source,
                fallback_reason,
            )
    for adapter, config in discovered:
        if adapter.identity.name == DECISION_CAPABILITY and decision_spec is not None:
            results.append((adapter, _apply_decision_spec(config, decision_spec)))
            _check_decision_spec_activation(
                source, decision_spec, revision=revision, cache_dir=cache_dir
            )
            continue
        if adapter.identity.name == DECISION_CAPABILITY:
            # No decision_specs: the published `decision:` block, if any, is
            # unresolved and the carried layout applies as before.
            config = {k: v for k, v in config.items() if k != "decision"}
        merged_config, invalid_reason = _apply_carried_decider_config(
            adapter.identity.name, config
        )
        if merged_config is None:
            assert invalid_reason is not None
            skip_reasons[adapter.identity.name] = invalid_reason
            continue
        if adapter.identity.name == DECISION_CAPABILITY and isinstance(
            merged_config.get("invocation_text"), str
        ):
            merged_invocation_text = merged_config["invocation_text"]
        results.append((adapter, merged_config))
    if merged_invocation_text is not None:
        _check_decision_template_invocation(
            source,
            revision=revision,
            cache_dir=cache_dir,
            merged_invocation_text=merged_invocation_text,
        )
    return results, skip_reasons


# Supported adapter_index.json `technology` values. A probe is a classifier head
# that answers with one label token; it activates and generates like a LoRA, so
# it is registered as one.
_EMBEDDED_TECHNOLOGIES = frozenset({"lora", "alora", "probe"})


def _is_supported_embedded_technology(technology: object) -> bool:
    """Return whether an `adapter_index.json` entry names a supported technology.

    Args:
        technology (object): Raw `technology` value from an index entry.

    Returns:
        bool: `True` for a supported technology string, `False` for an
        unsupported technology or a non-string value.
    """
    return isinstance(technology, str) and technology in _EMBEDDED_TECHNOLOGIES


def get_adapter_for_intrinsic(
    intrinsic_name: str,
    intrinsic_adapter_types: list[AdapterType] | tuple[AdapterType, ...],
    available_adapters: dict[str, T],
) -> T | None:
    """Find an adapter from a dict of available adapters based on the adapter function name and its allowed adapter types.

    Args:
        intrinsic_name (str): The name of the adapter function, e.g. `"answerability"`.
        intrinsic_adapter_types (list[AdapterType] | tuple[AdapterType, ...]): The
            adapter types allowed for this adapter function, e.g.
            `[AdapterType.ALORA, AdapterType.LORA]`.
        available_adapters (dict[str, T]): The available adapters to choose from;
            maps `adapter.qualified_name` to the adapter object.

    Returns:
        T | None: The first matching adapter found, or `None` if no match exists.
    """
    adapter = None
    for adapter_type in intrinsic_adapter_types:
        qualified_name = f"{intrinsic_name}_{adapter_type.value}"
        adapter = available_adapters.get(qualified_name)
        if adapter is not None:
            break

    return adapter


def _alora_invocation_sequence_present(
    prompt_token_ids: Sequence[int], invocation_tokens: Sequence[int]
) -> bool:
    """Return whether an aLoRA's declared invocation token sequence occurs in a prompt.

    An aLoRA only activates from the point where PEFT finds this exact
    contiguous token-id subsequence in the assembled prompt
    (`peft.tuners.lora.variants.calculate_alora_offsets`). When it is absent,
    PEFT sets the activation offset to `None` and generation silently runs
    against the base model with no error and no warning. This
    function is the check Mellea runs itself, since PEFT does not surface the
    mismatch: it holds both the loaded adapter's declared sequence and the
    prompt it just assembled.

    The check is deliberately a token-id subsequence search over the fully
    assembled prompt, not a substring search over instruction text: tokeniser
    merges across a text boundary (e.g. `>` and the following `:` fusing into
    one token) can make a sequence that looks present in the source text
    absent from the actual token ids, and vice versa for sequences supplied by
    the chat template rather than the instruction.

    Matches anywhere the sequence occurs, not only at the offset PEFT would
    actually activate from (PEFT itself uses the *last* match; see
    `calculate_alora_offsets`). If the exact token sequence happens to occur
    earlier in the prompt (e.g. literally present in older conversation
    turns), this returns `True` even though the adapter would activate from
    that earlier, unintended position rather than not at all. That is a
    different failure mode (wrong span, not no activation) and is not
    detected here.

    Args:
        prompt_token_ids: Token ids of the assembled prompt that will be sent
            to the model.
        invocation_tokens: The aLoRA's declared `alora_invocation_tokens`.

    Returns:
        bool: `True` if `invocation_tokens` is empty (nothing declared to look
        for) or occurs contiguously in `prompt_token_ids`; `False` otherwise.
    """
    inv = list(invocation_tokens)
    if not inv:
        return True
    prompt = list(prompt_token_ids)
    n = len(inv)
    if n > len(prompt):
        return False
    return any(prompt[i : i + n] == inv for i in range(len(prompt) - n + 1))


def _fire_phase_complete_hook(name: str, phase: str, duration_ms: float) -> None:
    """Fire the `adapter_function_phase_complete` metric hook for a phase that already ran.

    Split out of `_run_adapter_phase` so a caller that must guarantee cleanup
    after a phase's side effect; e.g. `adapter_scope` guaranteeing
    `deactivate()` runs once `activate()` has succeeded; can run the side
    effect and this hook fire under separate exception handling. A hook-dispatch
    failure is logged and ignored: observability must not turn a completed
    lifecycle phase into an operation failure.

    Args:
        name: Adapter function name, used as the metric's `name` field.
        phase: Lifecycle phase name; must be a valid
            `AdapterFunctionPhaseCompletePayload.phase` value.
        duration_ms: Wall-clock duration of the phase, in milliseconds.
    """
    if not has_plugins(HookType.ADAPTER_FUNCTION_PHASE_COMPLETE):
        return
    from ...plugins.hooks.adapter_function import AdapterFunctionPhaseCompletePayload

    payload = AdapterFunctionPhaseCompletePayload(
        name=name, phase=phase, duration_ms=duration_ms
    )
    try:
        hook_coro = invoke_hook(HookType.ADAPTER_FUNCTION_PHASE_COMPLETE, payload)
        _run_async_in_thread(hook_coro)
    except Exception:
        MelleaLogger.get_logger().warning(
            f"adapter_function_phase_complete hook dispatch failed for {name!r} "
            f"during {phase!r}; ignoring so it does not turn a completed phase "
            "into an operation failure.",
            exc_info=True,
        )


def _run_adapter_phase(name: str, phase: str, phase_fn: Callable[[], None]) -> None:
    """Run one lifecycle phase and fire its phase-complete metric hook.

    Fires the hook only; it does not open a span. Span production belongs to a
    plugin (#1464, #1466), not to code under `mellea/backends/`.

    The hook fires **only when the phase succeeds**, matching the name of
    `ADAPTER_FUNCTION_PHASE_COMPLETE`: a phase that raised did not complete. If
    `phase_fn` raises, the exception propagates and no phase event is emitted, so
    a consumer reconciling phase counts against invocation counts will see the
    failure only at invocation level, where `outcome` and `error` carry it.

    Args:
        name: Adapter function name, used as the metric's `name` field.
        phase: Lifecycle phase name; must be a valid
            `AdapterFunctionPhaseCompletePayload.phase` value.
        phase_fn: The zero-argument callable implementing the phase (e.g.
            `adapter.weights.activate`).
    """
    started_at = time.monotonic()
    phase_fn()
    _fire_phase_complete_hook(name, phase, (time.monotonic() - started_at) * 1000.0)


def _fire_invocation_complete(
    *,
    name: str,
    revision: str | None,
    binding_type: str,
    adapter_type: str,
    outcome: Literal["success", "schema_error", "error"],
    error: BaseException | None,
) -> None:
    """Fire the `adapter_function_invocation_complete` metric hook.

    Args:
        name: Adapter function name.
        revision: Catalog revision of the adapter, or `None` if unpinned.
        binding_type: Weight-binding reality the adapter ran under.
        adapter_type: Adapter mechanism (e.g. `"lora"`, `"alora"`).
        outcome: Invocation outcome.
        error: The exception raised during invocation, or `None` on success.
    """
    if not has_plugins(HookType.ADAPTER_FUNCTION_INVOCATION_COMPLETE):
        return
    from ...plugins.hooks.adapter_function import (
        AdapterFunctionInvocationCompletePayload,
    )

    payload = AdapterFunctionInvocationCompletePayload(
        name=name,
        revision=revision,
        binding_type=binding_type,
        adapter_type=adapter_type,
        outcome=outcome,
        error=error,
    )
    hook_coro = invoke_hook(HookType.ADAPTER_FUNCTION_INVOCATION_COMPLETE, payload)
    _run_async_in_thread(hook_coro)


# The full adapter-input surface `add_adapter` advertises. The legacy abc
# `Adapter` (LocalFile/PEFT) and the core dataclass adapter (`_AdapterCore`,
# Embedded/ServerMediated) are disjoint hierarchies, so the accepted type is
# their union. Concrete backends accept this union and raise `TypeError` for the
# adapter realities they do not implement; the same "reject unsupported reality"
# contract the reality-specific verbs use. See the module note on the mixin-vs-
# generic trade-off for why this is a runtime, not a type-parameter, guarantee.
AdapterInput: TypeAlias = Adapter | _AdapterCore | LocalFileBinding


def validate_prompt_config(config: dict, *, name: str, source: str) -> None:
    """Raise if a prompt io.yaml `config` is not usable for a prompt fallback.

    `instruction` is optional in the io.yaml schema but required for a prompt
    fallback, which injects it at rewrite time.

    Args:
        config: The parsed prompt io.yaml mapping.
        name: The adapter function name, for the error message.
        source: Where the config came from (repo/slot/path), for the error message.

    Raises:
        ValueError: `config` lacks a non-empty `instruction`.
    """
    instruction = config.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(
            f"Prompt io.yaml for adapter function {name!r} ({source}) has no "
            f"usable 'instruction' (missing or empty), which a prompt fallback "
            f"requires."
        )


def _normalize_adapter_type_filter(
    adapter_types: "tuple[AdapterType, ...] | None",
) -> frozenset[str] | None:
    """Convert an `adapter_types` filter to a set of type strings.

    Raises:
        ValueError: `adapter_types` is empty.
    """
    if adapter_types is None:
        return None
    if len(adapter_types) == 0:
        raise ValueError(
            "adapter_types must name at least one adapter type; pass None to allow "
            "every adapter type."
        )
    return frozenset(AdapterType(t).value for t in adapter_types)


def _format_adapter_type_filter(allowed: frozenset[str]) -> str:
    """Format an allowed-type set for an error message, e.g. `('alora', 'lora')`."""
    return repr(tuple(sorted(allowed)))


def _format_removal_hint(backend: "AdapterMixin", adapter: "_AdapterCore") -> str:
    """Format how to remove a registered adapter, for an error message."""
    key = _composed_adapter_key(adapter)
    if isinstance(adapter.weights, LocalFileBinding):
        return f"Free it first with its binding's `release()` (registered as {key!r})."
    if type(backend).remove_adapter is AdapterMixin.remove_adapter:
        return (
            f"{type(backend).__name__} cannot deregister adapters; use a new "
            "backend instance."
        )
    return f"Free it first with `backend.remove_adapter({key!r})`."


def _validate_registered_type(
    backend: "AdapterMixin",
    name: str,
    found: "_AdapterCore",
    allowed: frozenset[str] | None,
) -> "_AdapterCore":
    """Return `found` if its type is in `allowed`.

    Raises:
        ValueError: `found`'s type is not in `allowed`.
    """
    if allowed is None or found.identity.adapter_type in allowed:
        return found
    raise ValueError(
        f"Adapter function {name!r} is already registered on "
        f"{type(backend).__name__} as {found.identity.adapter_type!r}, which "
        f"adapter_types={_format_adapter_type_filter(allowed)} excludes. "
        f"{_format_removal_hint(backend, found)}"
    )


def _register_available_composed_adapter(
    backend: "AdapterMixin",
    name: str,
    base: str,
    metadata: IntrinsicsCatalogEntry,
    allowed: frozenset[str] | None = None,
) -> None:
    """Register the first adapter in the fallback chain that exists for `base`.

    Probes aLoRA, LoRA, a model-specific prompt, then the `"any"` prompt via a tiny
    `io.yaml` fetch — advancing only on the not-found `AdapterNotFoundError`, letting
    other errors propagate — and registers a `LocalFileBinding` (trained) or a
    `PromptBinding` (prompt, warning on `"any"`) for the first hit. Trained probes are
    limited to the catalogue's `adapter_types` for the capability; the trial-fetch is
    the only per-model presence signal. `allowed`, when given, skips the rungs whose
    type it excludes.

    Module-level, not a method, so a spec'd mock backend in tests drives the real
    walk.

    Raises:
        AdapterNotFoundError: No adapter or prompt fallback allowed by `allowed`
            exists for `name` on `base`.
    """
    for adapter_type in _TRAINED_TYPE_PREFERENCE:
        # Skip a type the catalogue doesn't list, so a stray Hub dir can't win a denied type.
        if adapter_type not in metadata.adapter_types:
            continue
        if allowed is not None and adapter_type.value not in allowed:
            continue
        try:
            intrinsics.obtain_io_yaml(
                name,
                base,
                metadata.repo_id,
                revision=metadata.revision,
                adapter_type=adapter_type.value,
            )
        except AdapterNotFoundError:
            continue
        backend.add_adapter(
            _AdapterCore(
                identity=Identity(
                    name=name,
                    adapter_type=adapter_type.value,  # type: ignore[arg-type]
                    capability=metadata.effective_capability,
                ),
                io_contract=get_io_contract(name),
                weights=LocalFileBinding(
                    name=name,
                    adapter_type=adapter_type,
                    repo_id=metadata.repo_id,
                    revision=metadata.revision,
                ),
            )
        )
        return

    if allowed is not None and AdapterType.PROMPT.value not in allowed:
        raise AdapterNotFoundError(
            f"Could not resolve an adapter of type "
            f"{_format_adapter_type_filter(allowed)} for adapter function "
            f"{name!r} on base model {base!r} from {metadata.repo_id}."
        )

    try:
        io_yaml_path, used_any = intrinsics.resolve_prompt_io_yaml(
            name, base, metadata.repo_id, revision=metadata.revision
        )
    except AdapterNotFoundError as e:
        wanted = (
            "an adapter (aLoRA/LoRA) or prompt fallback"
            if allowed is None
            else f"an adapter of type {_format_adapter_type_filter(allowed)}"
        )
        raise AdapterNotFoundError(
            f"Could not resolve {wanted} for adapter function {name!r} on base "
            f"model {base!r} from {metadata.repo_id}."
        ) from e

    target_model = "any" if used_any else base
    if used_any:
        MelleaLogger.get_logger().warning(
            f"No adapter or model-specific prompt found for adapter function "
            f"{name!r} on base model {base!r}; falling back to the "
            "model-agnostic 'any' prompt, which is sub-par relative to a "
            "model-specific one."
        )
    source = f"on model slot {target_model!r} in {metadata.repo_id} at {io_yaml_path}"
    try:
        prompt_config = make_config_dict(config_file=io_yaml_path)
    except ValueError as e:
        raise ValueError(
            f"Prompt io.yaml for adapter function {name!r} ({source}) is invalid: {e}"
        ) from e
    validate_prompt_config(prompt_config, name=name, source=source)
    backend.add_adapter(
        _AdapterCore(
            identity=Identity(
                name=name,
                adapter_type="prompt",
                capability=metadata.effective_capability,
            ),
            io_contract=get_io_contract(name),
            weights=PromptBinding(
                name=name,
                repo_id=metadata.repo_id,
                revision=metadata.revision,
                target_model_name=target_model,
            ),
        ),
        config=prompt_config,
    )


class AdapterMixin(Backend, abc.ABC):
    """Mixin class for backends capable of utilizing adapters.

    Three verbs are universal across every adapter reality (LocalFile/PEFT,
    Embedded/Granite Switch, ServerMediated): `base_model_name`,
    `add_adapter`, and `list_adapters`. The remaining five verbs are
    reality-specific; a concrete backend overrides only the verb(s) matching
    its own reality; the others keep raising `NotImplementedError`.

    Attributes:
        base_model_name (str): The short model name used to identify adapter
            variants (e.g. `"granite-3.3-8b-instruct"` for
            `"ibm-granite/granite-3.3-8b-instruct"`).
    """

    _supports_composed_adapters: ClassVar[bool] = False
    """Whether this backend's `add_adapter` understands a composed `Adapter`.

    Opt-in, defaulting to `False`: `_uses_embedded_adapters` predates the
    composed `Adapter` contract (Epic #929, issue #1144), so a third-party
    subclass can already be reachable from `resolve_adapter()`'s embedded
    branch while its `add_adapter` only accepts a non-composed adapter.
    Signature inspection cannot distinguish "modern" from "legacy" here; a
    `**kwargs` catch-all present for unrelated reasons, or a pre-existing
    `config` parameter meaning something else entirely, both read as "accepts
    config=". Only an explicit declaration can carry that fact; `LocalHFBackend`
    and `OpenAIBackend` both set this to `True`.
    """

    _adapter_skip_reasons: dict[str, str] = {}
    """Reasons a capability was skipped at embedded-adapter discovery time.

    Class-level empty-dict default: writers assign a fresh instance dict
    (never mutate in place), so the class default stays read-only.
    Populated by the discovery paths (`resolve_adapter` itself and
    `register_embedded_adapter_model`) when a merged decider config fails
    validation or a template check fails.
    """

    _warned_about: set[str]
    """Warn-once keys; set per instance by `FormatterBackend.__init__`."""

    # ---- Universal verbs (every adapter reality) ----

    @property
    @abc.abstractmethod
    def base_model_name(self) -> str:
        """Return the short model name used for adapter variant lookup.

        Returns:
            str: The base model name (e.g. `"granite-3.3-8b-instruct"`).
        """

    @abc.abstractmethod
    def add_adapter(self, adapter: AdapterInput, *, config: dict | None = None) -> None:
        """Register an adapter with this backend so it can be loaded later.

        The adapter must not already have been added to a different backend.
        Concrete backends accept the full `AdapterInput` union but raise
        `TypeError` for adapter realities they do not implement (e.g. a PEFT
        backend rejects an embedded adapter), so a statically valid call may
        still be rejected at runtime.

        `config` is the raw io.yaml mapping for a composed `Adapter`/
        `_AdapterCore` whose `weights` is an `EmbeddedBinding` or
        `ServerMediatedBinding`. Those realities do not retain the raw
        configuration required by the legacy rewriter, so it must be supplied
        at registration rather than being fetched lazily like a
        `LocalFileBinding`'s io.yaml.

        Args:
            adapter (AdapterInput): The adapter to register with this backend.
            config (dict | None): Raw io.yaml config for a composed
                `EmbeddedBinding` or `ServerMediatedBinding` adapter. Ignored
                (and rejected) for every other adapter reality.

        Raises:
            TypeError: If `adapter` belongs to a reality this backend does not
                support, or `config` is given for a reality other than a
                composed `EmbeddedBinding` or `ServerMediatedBinding` adapter.
            ValueError: If `adapter.weights` is an `EmbeddedBinding` or
                `ServerMediatedBinding` and `config` is not given —
                registering it without a config would make it discoverable
                but permanently unable to generate.
        """

    @abc.abstractmethod
    def list_adapters(self) -> list[str]:
        """Return the qualified names of all adapters registered with this backend.

        Returns:
            list[str]: Qualified adapter names for all adapters that have been
                registered via `add_adapter`.
        """
        ...

    # ---- Reality-specific verbs ----

    def load_peft_adapter(self, adapter_qualified_name: str) -> None:
        """Load a previously registered PEFT adapter into the underlying model.

        LocalFile/PEFT reality only (e.g. a locally hosted Hugging Face
        model). The adapter must have been registered via `add_adapter`
        before calling this method.

        Args:
            adapter_qualified_name (str): The `adapter.qualified_name` of the
                adapter to load.

        Raises:
            NotImplementedError: If this backend's adapter reality is not
                LocalFile/PEFT.
        """
        raise NotImplementedError(
            f"Backend type {type(self)} does not support load_peft_adapter()."
        )

    def unload_peft_adapter(self, adapter_qualified_name: str) -> None:
        """Unload a previously loaded PEFT adapter from the underlying model.

        LocalFile/PEFT reality only (e.g. a locally hosted Hugging Face
        model).

        Args:
            adapter_qualified_name (str): The `adapter.qualified_name` of the
                adapter to unload.

        Raises:
            NotImplementedError: If this backend's adapter reality is not
                LocalFile/PEFT.
        """
        raise NotImplementedError(
            f"Backend type {type(self)} does not support unload_peft_adapter()."
        )

    def remove_adapter(self, adapter_qualified_name: str) -> None:
        """Deregister a previously added adapter, freeing its qualified name for reuse.

        The inverse of `add_adapter()`. LocalFile/PEFT bindings call this from
        `LocalFileBinding.release()` after unloading their weights. Embedded
        backends use it to clear their registration and cached configuration;
        their weights are already part of the served model, so there is no
        unload step.

        Args:
            adapter_qualified_name (str): The `adapter.qualified_name` of the
                adapter to deregister.

        Raises:
            NotImplementedError: If this backend's adapter reality does not
                support deregistration.
        """
        raise NotImplementedError(
            f"Backend type {type(self)} does not support remove_adapter()."
        )

    def activate_peft_adapter(self, adapter_qualified_name: str) -> None:
        """Switch a previously loaded PEFT adapter on for subsequent generation.

        LocalFile/PEFT reality only (e.g. a locally hosted Hugging Face
        model). The adapter must have been loaded via `load_peft_adapter`
        before calling this method.

        Args:
            adapter_qualified_name (str): The `adapter.qualified_name` of the
                adapter to activate.

        Raises:
            NotImplementedError: If this backend's adapter reality is not
                LocalFile/PEFT.
        """
        raise NotImplementedError(
            f"Backend type {type(self)} does not support activate_peft_adapter()."
        )

    def deactivate_peft_adapter(self, adapter_qualified_name: str) -> None:
        """Switch off any active PEFT adapter so generation uses the base model.

        LocalFile/PEFT reality only (e.g. a locally hosted Hugging Face
        model).

        Args:
            adapter_qualified_name (str): The `adapter.qualified_name` of the
                adapter to deactivate. Accepted for symmetry with
                `activate_peft_adapter`; the underlying primitive clears all
                active PEFT adapters regardless of name.

        Raises:
            NotImplementedError: If this backend's adapter reality is not
                LocalFile/PEFT.
        """
        raise NotImplementedError(
            f"Backend type {type(self)} does not support deactivate_peft_adapter()."
        )

    def _adapter_activation_lock(
        self,
    ) -> contextlib.AbstractContextManager[bool | None]:
        """Exclusivity lock to hold while calling activate/deactivate and dict writes.

        Default is a no-op (`contextlib.nullcontext()`). Backends whose
        activation verbs mutate shared, non-thread-safe state (e.g.
        `LocalHFBackend`'s underlying PEFT model) override this to return
        their own lock, so callers like `LocalFileBinding.activate()` get
        the same exclusivity `_generate_with_adapter_lock` relies on.
        `add_adapter()`'s registration-dict writes also hold it, briefly.

        Innermost in the adapter lock order
        (`_adapter_resolve_lock` -> `binding._lifecycle_lock` ->
        `_adapter_activation_lock`). Never hold this lock across a
        `WeightsBinding` lifecycle verb (`prepare`/`activate`/`deactivate`/
        `release`) or across any I/O; those take `_lifecycle_lock`, and
        holding activation across them inverts the order and can deadlock
        against a concurrent lifecycle call on the same binding.

        A code path already holding this lock can re-enter it: on
        `LocalHFBackend`, `_generate_composed_local_file_with_adapter_scope` holds
        `_generation_lock` for the whole generation, and the
        `LocalFileBinding` verbs it drives through `adapter_scope()`
        take `_adapter_activation_lock()` again on the same thread. An
        override must therefore return a reentrant lock (`threading.RLock`,
        as `LocalHFBackend` does); a plain `threading.Lock` here is a real
        deadlock hazard.
        """
        return contextlib.nullcontext()

    def _adapter_resolve_lock(self) -> contextlib.AbstractContextManager[bool | None]:
        """Exclusivity lock for discovery-plus-registration orchestration.

        Default is a no-op (`contextlib.nullcontext()`). Held by
        `resolve_adapter()` and `register_embedded_adapter_model()` across
        their catalogue/Hugging Face Hub discovery I/O and their
        `add_adapter()` calls.

        Outermost in the adapter lock order
        (`_adapter_resolve_lock` -> `binding._lifecycle_lock` ->
        `_adapter_activation_lock`). Deliberately a separate lock from
        `_adapter_activation_lock`, not a reuse of it: the activation lock is
        taken *inside* every `WeightsBinding` lifecycle verb, so holding it
        across `add_adapter()`; which can call those verbs; would invert
        the order and deadlock against a concurrent `prepare()`/`release()`
        on the same binding.

        Must not be acquired while already holding
        `_adapter_activation_lock()`; that reverses the order. No
        production caller does: `resolve_adapter()` runs before the backend
        takes its generation lock, not after (see
        `mellea/stdlib/components/intrinsic/_util.py`).

        An override must return a reentrant lock (`threading.RLock`) for the
        same same-thread-reentry reason `_adapter_activation_lock()`
        documents.

        Known limitation: a `HookType.ADAPTER_FUNCTION_PHASE_COMPLETE`
        subscriber must not synchronously call `resolve_adapter()`,
        `register_embedded_adapter_model()`, or `add_adapter()` with a
        composed `Adapter` on this same backend. `LocalFileBinding.prepare()`
        fires that hook via `_run_async_in_thread`, which blocks the calling
        thread on a dedicated event-loop thread's result; if this lock is
        held at that point (as it is for the whole body of the three methods
        above) and the hook's handler re-enters one of them on the same
        backend, the event-loop thread blocks on this lock while the original
        thread blocks waiting for the event-loop thread: deadlock. No shipped
        caller does this today.
        """
        return contextlib.nullcontext()

    def resolve_adapter(
        self, name: str, adapter_types: tuple[AdapterType, ...] | None = None
    ) -> _AdapterCore:
        """Find or lazily register an adapter by capability name.

        Default implementation preserves Phase 0 behaviour, using the internal
        `_added_adapters` dict that concrete backends maintain.  Override in
        Phase 2 (see epic #929) to implement proper lifecycle management.

        Args:
            name (str): Capability name (e.g. `"answerability"`).
            adapter_types (tuple[AdapterType, ...] | None): Adapter types this
                resolve may register. A filter, not a priority list: the walk
                order is unchanged. `None` allows every type.

        Returns:
            _AdapterCore: The registered adapter with the given capability.

        Raises:
            ValueError: If the backend has no model ID.
            ValueError: If `adapter_types` is an empty tuple.
            ValueError: If `name` is already registered as a type not in
                `adapter_types`.
            ValueError: If the backend serves `name` only as types not in
                `adapter_types`.
            AdapterNotFoundError: If no adapter of a type in `adapter_types`
                exists for `name` on the base model.
            KeyError: If the adapter cannot be found after registration.

        Note:
            A cold first resolve holds `_adapter_resolve_lock()` across any
            Hugging Face Hub download it triggers, so it can stall every
            other caller of *that* lock (other resolves,
            `register_embedded_adapter_model()`); including a resolve on
            the asyncio event-loop thread inside a gathered set of
            coroutines. It does **not** stall generation or activation:
            `_adapter_resolve_lock` is a separate lock from
            `_adapter_activation_lock`, deliberately (see the lock-order note
            on `_adapter_activation_lock()`). A warm cache after the first
            resolve avoids the download either way.
        """
        allowed = _normalize_adapter_type_filter(adapter_types)
        found = self._find_adapter(name)
        if found is not None:
            return _validate_registered_type(self, name, found, allowed)

        base = self.base_model_name
        if base is None:
            raise ValueError(
                f"Backend has no model ID; cannot resolve adapter {name!r}"
            )

        # add_adapter()'s own duplicate check is an unguarded read-then-write on
        # _added_adapters, which races under concurrent first-time resolves for
        # the same name. `_adapter_resolve_lock()` closes it: a no-op by default,
        # and each concrete backend's reentrant lock otherwise. Deliberately not
        # `_adapter_activation_lock()`: that lock is taken *inside*
        # `add_adapter()`'s composed-LocalFileBinding branch around the dict
        # writes only, and inside every `WeightsBinding` lifecycle verb; holding
        # it here, across the whole discover-and-register loop below (which calls
        # `add_adapter()`, which can call `binding.prepare()`), would invert the
        # adapter lock order and deadlock against a concurrent
        # `prepare()`/`release()` on the same binding.
        with self._adapter_resolve_lock():
            # Re-check now the lock is held: a concurrent resolve may have already
            # registered this name. Without this, the loser redundantly re-fetches
            # and then hits the backend's own duplicate guard, which logs a
            # misleading "client code ... not idempotent" warning.
            found = self._find_adapter(name)
            if found is not None:
                return _validate_registered_type(self, name, found, allowed)

            if getattr(self, "_uses_embedded_adapters", False):
                repo_id = (
                    getattr(self, "_adapter_source", None)
                    or getattr(self, "_model_id", None)
                    or base
                )
                # Register composed Adapters discovered from the Granite Switch
                # source. Valid only for backends whose add_adapter supports the
                # Embedded/Granite Switch reality (currently OpenAIBackend and
                # LocalHFBackend when configured with load_embedded_adapters=True).
                #
                # Passing config= lets add_adapter() cache it atomically with
                # registration, gated behind its own duplicate-key guard; a
                # refused duplicate (a different object already holds the
                # key) therefore never reaches the config write, so this
                # can't clobber a live adapter's cached config the way a
                # register-then-separately-cache sequence could.
                discovered, skip_reasons = _discover_embedded_adapters(
                    repo_id,
                    revision=getattr(self, "_adapter_revision", "main"),
                    intrinsic_name=name,
                )
                if skip_reasons:
                    self._adapter_skip_reasons = {
                        **self._adapter_skip_reasons,
                        **skip_reasons,
                    }
                if allowed is not None:
                    allowed_discovered = [
                        e for e in discovered if e[0].identity.adapter_type in allowed
                    ]
                    if discovered and not allowed_discovered:
                        served = tuple(
                            sorted({a.identity.adapter_type for a, _ in discovered})
                        )
                        raise ValueError(
                            f"Adapter function {name!r} is not available as "
                            f"{_format_adapter_type_filter(allowed)} on this "
                            f"backend: {repo_id!r} serves it as {served!r}."
                        )
                    discovered = allowed_discovered
                for a, config in _dedupe_embedded_adapters(discovered):
                    self.add_adapter(a, config=config)
            else:
                metadata = fetch_intrinsic_metadata(name)
                if self._supports_composed_adapters:
                    # Register whichever allowed adapter (or prompt) actually
                    # exists for this base model.
                    _register_available_composed_adapter(
                        self, name, base, metadata, allowed
                    )
                else:
                    # A backend that does not support composed adapters predates
                    # the composed-Adapter contract (Epic #929, issue #1144).
                    # Its `add_adapter` only accepted the now-removed
                    # `IntrinsicAdapter` shim, so there is no longer a shape it
                    # can register here. `LocalHFBackend` and `OpenAIBackend`
                    # both set `_supports_composed_adapters = True`; a
                    # third-party subclass reachable here must do the same.
                    raise ValueError(
                        f"Backend {type(self).__name__!r} does not support "
                        f"composed adapters, so adapter function {name!r} cannot "
                        "be registered. Set `_supports_composed_adapters = True` "
                        "and have `add_adapter` accept a composed `Adapter`."
                    )

        found = self._find_adapter(name)
        if found is not None:
            return _validate_registered_type(self, name, found, allowed)

        # `_find_adapter` only matches `_AdapterCore` entries. If registration
        # above silently failed because a `LocalFileBinding` already claims a
        # colliding qualified name (both registration paths share the
        # `f"{name}_{type}"` key space), say so — the alternative is an opaque
        # KeyError that gives no hint the two registration paths collided.
        # list(...): same concurrent-mutation hazard as `_find_adapter` — snapshot
        # before iterating rather than holding a live view over `_added_adapters`.
        added = list(getattr(self, "_added_adapters", {}).items())
        blocking = next(
            (
                v
                for k, v in added
                if k.startswith(f"{name}_") and not isinstance(v, _AdapterCore)
            ),
            None,
        )
        if blocking is not None:
            blocking_name = getattr(blocking, "qualified_name", None)
            raise KeyError(
                f"Adapter {name!r} not found after registration: a "
                f"{type(blocking).__name__} is already registered under "
                f"{blocking_name!r}, which collides with {name!r}'s auto-registration "
                "path. LocalFileBinding and resolve_adapter()/intrinsic-helper "
                "registrations share the same qualified-name key space on this "
                "backend and cannot both claim it."
            )

        skip_reason = self._adapter_skip_reasons.get(name)
        if skip_reason:
            raise KeyError(
                f"Adapter {name!r} not found after registration: {skip_reason}"
            )
        raise KeyError(f"Adapter {name!r} not found after registration")

    @contextlib.contextmanager
    def adapter_scope(self, adapter: "_AdapterCore | None"):  # type: ignore[type-arg]
        """Context manager wrapping adapter activation and deactivation.

        A no-op when `adapter` is `None`. Otherwise: activates
        `adapter.weights`, yields, then always deactivates; even if the `with`
        body raises. Each phase fires `ADAPTER_FUNCTION_PHASE_COMPLETE`, and
        `ADAPTER_FUNCTION_INVOCATION_COMPLETE` fires on the way out, carrying the
        overall outcome.

        This method fires hooks only; it does not open spans. Span production is a
        plugin's job (see #1464 for the rule and #1466 for the adapter-function
        spans), and the `ADAPTER_FUNCTION_*` family currently has no start hook for
        a plugin to open a span on. Hook dispatch goes through
        `_run_async_in_thread` (no timeout): the dispatching call blocks the
        calling thread, but the hook coroutine itself runs on the shared
        `_EventLoopHandler` event-loop thread. A subscriber that blocks on
        something the dispatching thread is holding deadlocks rather than
        merely stalls; e.g. on `LocalHFBackend`, an intrinsic caller holds
        `_generation_lock` across the whole scope, so a subscriber that
        re-enters any `_generation_lock` path blocks the event-loop thread
        while its owner waits on that same event loop, and reentrance cannot
        bridge the gap. Even without such re-entry, a slow or blocking-mode
        `ADAPTER_FUNCTION_*` subscriber delays whatever holds this scope open.

        `deactivate()` is guarded on `activate()`'s own side effect having
        completed, not on the activate phase's hook dispatch also succeeding.
        If a plugin subscribed to `ADAPTER_FUNCTION_PHASE_COMPLETE` raises after
        `activate()` already flipped the adapter on, `deactivate()` still runs —
        telemetry must not be able to strand the adapter active.

        Not atomic across the whole scope **by itself**: `_adapter_activation_lock()`
        is held only inside each of `activate()`/`deactivate()`'s own verb calls
        (see `LocalFileBinding.activate`), not for the `with` body in between.
        Two concurrent `adapter_scope()` calls on one backend can therefore
        interleave; one thread's body can run while a different adapter is
        active, activated by another thread's call; unless the caller closes
        that gap itself. Widening *this method's own* lock to span the whole
        scope was tried and reverted: it deadlocks the moment the body does
        real async generation from the thread that opened the scope, because
        that work runs on the shared event-loop thread while this thread holds
        the lock; a same-thread `RLock` doesn't help across threads.

        `LocalHFBackend._generate_composed_local_file_with_adapter_scope` is the
        reference
        example of a caller that *does* close the gap for its own call site: it
        holds `_generation_lock` around the entire scope, which is safe there
        only because the scope *body* is fully synchronous end to end and
        does no async generation work on the event loop (its only loop
        traffic during the scope is the hook dispatches described above —
        one-way submissions, not re-entry into this backend); concurrent
        invocations simply land on different threads and serialise on the
        lock, rather than one thread holding it while another does async work
        on the loop. A caller whose
        body awaits work that re-enters generation on another thread must not
        widen a lock this way; that reproduces the deadlock above.

        A caller composing `adapter_scope()` with `LocalHFBackend`'s *standard*
        (non-intrinsic) generation path still silently ignores it: that path
        (`_generate_with_adapter_lock`) always deactivates any adapter before
        generating, so wrapping `generate_from_context()` in `adapter_scope()`
        activates the adapter, generates against the base model anyway, then
        deactivates. Pre-existing, not specific to the intrinsic path this
        method now supports.

        `AdapterFunctionMetricsPlugin` in
        `mellea/telemetry/metrics_plugins.py` emits the adapter-function
        metrics; their instruments and attributes are defined in
        `mellea/telemetry/metrics.py`.

        Args:
            adapter: The adapter to activate, or `None` (no-op).

        Raises:
            TypeError: `adapter.weights` is not a `WeightsBinding` (e.g. an
                `EmbeddedBinding`, which has no activate()/deactivate() to
                scope; call its `apply_activation()` directly instead).
            BaseException: An error raised by activation, the `with` body, or
                deactivation. If both the body and deactivation fail, the body
                error remains primary and the deactivation error is chained.
        """
        if adapter is None:
            yield
            return

        name = adapter.identity.name
        # Prefer `resolved_revision()` over the raw `.revision` attribute: a
        # lazily-resolved binding (`revision=None`) still downloads and runs
        # against the catalogue's pinned SHA, so reporting the unresolved
        # `None` would mislabel an effectively-pinned invocation as unpinned.
        revision: str | None
        if isinstance(adapter.weights, LocalFileBinding):
            try:
                revision = adapter.weights.resolved_revision()
            except Exception:
                revision = adapter.weights.revision
        else:
            revision = cast(str | None, getattr(adapter.weights, "revision", None))
        binding_type = adapter.weights.binding_type
        adapter_type = adapter.identity.adapter_type

        # adapter_scope drives the WeightsBinding lifecycle (activate/deactivate);
        # a binding with no lifecycle (e.g. EmbeddedBinding) activates through its
        # own apply_activation() instead (issue #1142) and never reaches this scope.
        if not isinstance(adapter.weights, WeightsBinding):
            raise TypeError(
                f"adapter_scope() requires a WeightsBinding-backed adapter; "
                f"{binding_type!r} bindings have no activate()/deactivate() to "
                "scope. Call apply_activation() directly instead."
            )

        outcome: Literal["success", "schema_error", "error"] = "success"
        exception: BaseException | None = None
        activated = False
        body_exception: BaseException | None = None
        try:
            started_at = time.monotonic()
            try:
                adapter.weights.activate()
                activated = True
                _fire_phase_complete_hook(
                    name, "activate", (time.monotonic() - started_at) * 1000.0
                )
                try:
                    yield
                except BaseException as exc:
                    body_exception = exc
                    raise
            finally:
                if activated:
                    try:
                        _run_adapter_phase(
                            name, "deactivate", adapter.weights.deactivate
                        )
                    except BaseException as deactivate_exc:
                        if body_exception is None:
                            raise
                        body_exception.add_note(
                            "Adapter deactivation also failed: "
                            f"{type(deactivate_exc).__name__}: {deactivate_exc}"
                        )
        except AdapterSchemaMismatchError as exc:
            # Distinct from a generic error: this is the schema-drift signal the
            # `parse_failures` counter exists to detect, so collapsing it into
            # "error" would leave that counter permanently at zero. Reachable
            # today; `adapter_scope` is public, so a caller can parse inside the
            # scope; and it becomes the common case once #1465 moves generation
            # and parsing in here.
            outcome = "schema_error"
            exception = exc
            raise
        except BaseException as exc:
            outcome = "error"
            exception = exc
            raise
        finally:
            # A hook-dispatch failure here must not replace or mask the real
            # outcome computed above; that would turn a clean `with` block
            # into a thrown error, or swap a genuine body exception for a
            # telemetry-plumbing one. Log and swallow instead.
            try:
                _fire_invocation_complete(
                    name=name,
                    revision=revision,
                    binding_type=binding_type,
                    adapter_type=adapter_type,
                    outcome=outcome,
                    error=exception,
                )
            except Exception:
                MelleaLogger.get_logger().warning(
                    f"adapter_function_invocation_complete hook dispatch failed for "
                    f"{name!r}; ignoring so it doesn't mask the real outcome "
                    f"({outcome!r}).",
                    exc_info=True,
                )

    def _find_adapter(
        self, capability: str, adapter_types: tuple[str, ...] | None = None
    ) -> "_AdapterCore | None":
        """Return the first registered adapter matching capability and (optionally) type.

        Args:
            capability (str): Capability name (e.g. `"answerability"`).
            adapter_types (tuple[str, ...] | None): Adapter type strings in
                preference order (e.g. `("alora", "lora")`).  When provided,
                aLoRA is returned before LoRA if both are registered for the same
                capability.  `None` matches any type (insertion order wins).

        Returns:
            _AdapterCore | None: Matching adapter, or `None` if not found.
        """
        # Snapshot into a list: `_added_adapters` is no longer insert-only since
        # `remove_adapter()` (#1528) can delete from it. A concurrent `release()`
        # mutating the dict while this loop holds a live `.values()` view would
        # raise "dictionary changed size during iteration"; iterating a list
        # copy instead is immune to a mutation of the underlying dict.
        #
        # The snapshot also means this lookup can still see an entry that
        # `remove_adapter()` just popped — harmless today because a qualified
        # name is held by a single registered entry. `remove_adapter()` is
        # public, though, so any registered entry can be popped: re-check that
        # invariant when #1465 moves generation inside `adapter_scope`.
        adapters = list(getattr(self, "_added_adapters", {}).values())
        # LocalFile/PEFT composed Adapters (Epic #929, issue #1144) don't live
        # in _added_adapters; that dict holds their LocalFileBinding, keyed
        # for the PEFT lifecycle (see LocalHFBackend.add_adapter); only
        # _composed_adapters carries the _AdapterCore object this method
        # matches on. Embedded composed adapters may live in either, per
        # backend (LocalHFBackend uses _composed_adapters; OpenAIBackend
        # stores them directly in _added_adapters), so checking both here
        # keeps this method backend-agnostic without either backend needing
        # to override it.
        adapters += list(getattr(self, "_composed_adapters", {}).values())
        if adapter_types is None:
            for a in adapters:
                if isinstance(a, _AdapterCore) and (
                    a.identity.name == capability or a.identity.capability == capability
                ):
                    return a
            return None
        for preferred_type in adapter_types:
            for a in adapters:
                if (
                    isinstance(a, _AdapterCore)
                    and (
                        a.identity.name == capability
                        or a.identity.capability == capability
                    )
                    and a.identity.adapter_type == preferred_type
                ):
                    return a
        return None

    def _find_requirement_adapter(
        self, adapter_name: str, *, explicit: bool
    ) -> "_AdapterCore | None":
        """Return the adapter to validate a requirement with, or `None` for LLM-as-a-judge.

        An explicit `ALoraRequirement` gets whatever is registered; a plain
        `Requirement` gets only an aLoRA or a prompt, and a skipped adapter warns
        once.
        """
        found = self._find_adapter(adapter_name)
        if explicit or found is None:
            return found
        if found.identity.adapter_type in ("alora", "prompt"):
            return found
        warn_key = f"requirement_reroute_skips_{_composed_adapter_key(found)}"
        if warn_key not in self._warned_about:
            self._warned_about.add(warn_key)
            replace_hint = (
                ""
                if isinstance(found.weights, EmbeddedBinding)
                else (
                    " To route automatically, replace it with an aLoRA or prompt "
                    f"adapter. {_format_removal_hint(self, found)}"
                )
            )
            MelleaLogger.get_logger().warning(
                f"not rerouting requirements to the {adapter_name!r} adapter: it is "
                f"registered as {found.identity.adapter_type!r}, and automatic "
                "routing only uses an aLoRA or a prompt; using LLM-as-a-judge "
                "instead. To run it as is, use an ALoraRequirement."
                f"{replace_hint} To keep LLM-as-a-judge without this warning, set "
                "`default_to_constraint_checking_alora=False`."
            )
        return None

    def _check_one_adapter_per_capability(self, adapter: "_AdapterCore") -> None:
        """Raise if a different adapter for this name or capability is registered.

        Raises:
            ValueError: A different adapter for the same name or capability is
                already registered.
        """
        key = _composed_adapter_key(adapter)
        for name_or_capability in (adapter.identity.name, adapter.identity.capability):
            if name_or_capability is None:
                continue
            existing = self._find_adapter(name_or_capability)
            if existing is not None and _composed_adapter_key(existing) != key:
                raise ValueError(
                    f"Cannot register {key!r} on {type(self).__name__}: adapter "
                    f"function {name_or_capability!r} is already registered as "
                    f"{_composed_adapter_key(existing)!r}, and a backend holds one "
                    f"adapter per capability. {_format_removal_hint(self, existing)}"
                )
