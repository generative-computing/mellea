# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""E2E tests for intrinsics on the OpenAI backend with a Granite Switch model.

Starts a vLLM server hosting a Granite Switch model, creates an OpenAIBackend with
`embedded_adapters=True`, and runs each intrinsic that has matching test data
through the full generation path.
"""

import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest
import requests

from test.predicates import require_gpu

# ---------------------------------------------------------------------------
# Module-level markers
# ---------------------------------------------------------------------------
pytestmark = [
    pytest.mark.openai,
    pytest.mark.e2e,
    pytest.mark.vllm,
    require_gpu(min_vram_gb=12),
    pytest.mark.skipif(
        int(os.environ.get("CICD", 0)) == 1,
        reason="Skipping OpenAI intrinsics tests in CI",
    ),
]

# ---------------------------------------------------------------------------
# Imports (after markers so collection-time skips fire first)
# ---------------------------------------------------------------------------
from mellea.backends.model_ids import IBM_GRANITE_SWITCH_4_1_3B_PREVIEW
from mellea.backends.openai import OpenAIBackend
from mellea.formatters import TemplateFormatter
from mellea.stdlib import functional as mfuncs
from mellea.stdlib.components import Intrinsic, Message
from mellea.stdlib.components.docs.document import Document
from mellea.stdlib.components.intrinsic import core as intrinsic_core, guardian, rag
from mellea.stdlib.context import ChatContext
from test.formatters.granite.test_intrinsics_formatters import (
    _YAML_JSON_COMBOS_WITH_MODEL,
    YamlJsonCombo,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SWITCH_MODEL_ID = os.environ.get(
    "GRANITE_SWITCH_MODEL_ID", IBM_GRANITE_SWITCH_4_1_3B_PREVIEW.hf_model_name
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def vllm_switch_process():
    """Module-scoped vLLM process serving a Granite Switch model.

    If `VLLM_SWITCH_TEST_BASE_URL` is set the server is assumed to be running
    externally and no subprocess is started.
    """
    if os.environ.get("VLLM_SWITCH_TEST_BASE_URL"):
        # Verify the external server is serving the expected model.
        base = os.environ["VLLM_SWITCH_TEST_BASE_URL"]
        try:
            resp = requests.get(f"{base}/v1/models", timeout=5)
            resp.raise_for_status()
            served = {m["id"] for m in resp.json().get("data", [])}
            if SWITCH_MODEL_ID not in served:
                pytest.skip(
                    f"External vLLM server at {base} is not serving "
                    f"'{SWITCH_MODEL_ID}' (serving: {served})",
                    allow_module_level=True,
                )
        except requests.RequestException as exc:
            pytest.skip(
                f"Cannot reach external vLLM server at {base}: {exc}",
                allow_module_level=True,
            )
        yield None
        return

    if os.environ.get("VLLM_SWITCH_PHASE_PENDING") == "1":
        pytest.skip(
            "Deferred to the final Granite Switch phase", allow_module_level=True
        )

    if os.environ.get("VLLM_TEST_BASE_URL"):
        pytest.skip(
            "Generic vLLM server is active; Granite Switch tests require a separate server",
            allow_module_level=True,
        )

    # Require CUDA — vLLM does not support MPS
    try:
        subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(
            "No CUDA GPU detected — skipping vLLM OpenAI intrinsics tests",
            allow_module_level=True,
        )

    vllm_venv = os.environ.get("VLLM_VENV_PATH", ".vllm-venv")
    vllm_python = os.path.join(vllm_venv, "bin", "python")
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    existing_python = (
        subprocess.run(
            [
                vllm_python,
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
            ],
            capture_output=True,
            text=True,
        )
        if os.path.isfile(vllm_python)
        else None
    )
    if existing_python is None or existing_python.stdout.strip() != expected_python:
        subprocess.run(
            ["uv", "venv", vllm_venv, "--python", sys.executable, "--clear"], check=True
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", vllm_python, "vllm"], check=True
        )

    process = None
    try:
        process = subprocess.Popen(
            [
                vllm_python,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                SWITCH_MODEL_ID,
                "--served-model-name",
                SWITCH_MODEL_ID,
                "--dtype",
                "bfloat16",
                "--enable-prefix-caching",
                "--gpu-memory-utilization",
                "0.4",
                "--max-num-seqs",
                "256",
                "--max-model-len",
                "4096",
            ],
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        url = "http://127.0.0.1:8000/ping"
        timeout = 600
        start_time = time.time()

        while True:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                raise RuntimeError(
                    f"vLLM server exited before startup (code {process.returncode}).\n"
                    f"--- vLLM output ---\n{output}\n--- end ---"
                )
            try:
                response = requests.get(url, timeout=2)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Timed out waiting for vLLM health check at {url}")

        yield process

    except Exception as e:
        output = ""
        if process is not None and process.stdout:
            try:
                output = process.stdout.read()
            except Exception:
                pass
        skip_msg = (
            f"vLLM process not available: {e}\n"
            f"--- vLLM output ---\n{output}\n--- end ---"
        )
        print(skip_msg)
        pytest.skip(skip_msg, allow_module_level=True)

    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except Exception:
                    pass
                process.wait()


@pytest.fixture(scope="module")
def backend(vllm_switch_process):
    """OpenAI backend with embedded adapters auto-loaded from the switch model."""
    base_url = (
        os.environ.get("VLLM_SWITCH_TEST_BASE_URL", "http://127.0.0.1:8000") + "/v1"
    )
    return OpenAIBackend(
        model_id=SWITCH_MODEL_ID,
        formatter=TemplateFormatter(model_id=SWITCH_MODEL_ID),
        base_url=base_url,
        api_key="EMPTY",
        load_embedded_adapters=True,
    )


def _registered_intrinsic_names(backend: OpenAIBackend) -> set[str]:
    """Return the set of intrinsic names that have registered adapters."""
    names = set()
    for adapter in backend._added_adapters.values():
        names.add(adapter.identity.name)
    return names


def _get_matching_combos(backend: OpenAIBackend) -> dict[str, YamlJsonCombo]:
    """Filter test combos to those whose task matches a registered adapter."""
    registered = _registered_intrinsic_names(backend)
    return {
        k: v for k, v in _YAML_JSON_COMBOS_WITH_MODEL.items() if v.task in registered
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_chat_context(input_json: dict) -> ChatContext:
    """Build a ChatContext from the raw input JSON used by intrinsics tests.

    Parses messages and attaches any documents from `extra_body.documents`
    to the last user message.
    """
    ctx = ChatContext()
    messages_data = input_json.get("messages", [])
    docs_data = input_json.get("extra_body", {}).get("documents", [])

    documents = [
        Document(text=d["text"], title=d.get("title"), doc_id=d.get("doc_id"))
        for d in docs_data
    ]

    for i, msg in enumerate(messages_data):
        role = msg["role"]
        content = msg["content"]
        # Attach documents to the last message
        is_last = i == len(messages_data) - 1
        if is_last and documents:
            ctx = ctx.add(Message(role, content, documents=documents))
        else:
            ctx = ctx.add(Message(role, content))

    return ctx


# ---------------------------------------------------------------------------
# Parametrized test
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", params=list(_YAML_JSON_COMBOS_WITH_MODEL.keys()))
def intrinsic_combo(request, backend) -> YamlJsonCombo:
    """Yield each test combo that matches a registered adapter on the backend."""
    combo_name = request.param
    combo = _YAML_JSON_COMBOS_WITH_MODEL[combo_name]

    registered = _registered_intrinsic_names(backend)
    if combo.task not in registered:
        pytest.skip(
            f"Intrinsic '{combo.task}' has no registered adapter on this backend "
            f"(available: {registered})"
        )

    return combo._resolve_yaml()


@pytest.mark.qualitative
def test_intrinsic_generation(intrinsic_combo: YamlJsonCombo, backend: OpenAIBackend):
    """Run an intrinsic through the OpenAI backend and validate the result."""
    cfg = intrinsic_combo

    # Load input
    with open(cfg.inputs_file, encoding="utf-8") as f:
        input_json = json.load(f)

    # Load optional intrinsic kwargs
    intrinsic_kwargs = {}
    if cfg.arguments_file:
        with open(cfg.arguments_file, encoding="utf-8") as f:
            intrinsic_kwargs = json.load(f)

    # Build context and intrinsic action
    ctx = _build_chat_context(input_json)
    assert cfg.task is not None
    intrinsic = Intrinsic(cfg.task, intrinsic_kwargs=intrinsic_kwargs)

    # Run the full generation path
    result, _new_ctx = mfuncs.act(intrinsic, ctx, backend, strategy=None)

    # Validate that we got a non-empty result
    assert result.value is not None, f"Intrinsic '{cfg.task}' returned None"
    assert len(result.value) > 0, f"Intrinsic '{cfg.task}' returned empty string"

    # Validate that the result is parseable JSON
    try:
        json.loads(result.value)
    except json.JSONDecodeError:
        pytest.fail(
            f"Intrinsic '{cfg.task}' did not return valid JSON: {result.value[:200]}"
        )


# ---------------------------------------------------------------------------
# call_intrinsic tests — exercise the high-level convenience wrappers
# ---------------------------------------------------------------------------
_RAG_TEST_DATA = (
    pathlib.Path(__file__).parent.parent
    / "stdlib"
    / "components"
    / "intrinsic"
    / "testdata"
    / "input_json"
)


@pytest.fixture(scope="module")
def call_intrinsic_backend(vllm_switch_process):
    """OpenAI backend with embedded_adapters=False so call_intrinsic loads them dynamically."""
    base_url = (
        os.environ.get("VLLM_SWITCH_TEST_BASE_URL", "http://127.0.0.1:8000") + "/v1"
    )
    return OpenAIBackend(
        model_id=SWITCH_MODEL_ID,
        formatter=TemplateFormatter(model_id=SWITCH_MODEL_ID),
        base_url=base_url,
        api_key="EMPTY",
        load_embedded_adapters=False,
    )


def _read_rag_input(file_name: str) -> tuple[ChatContext, str, list[Document]]:
    """Load RAG test data and convert to Mellea types."""
    with open(_RAG_TEST_DATA / file_name, encoding="utf-8") as f:
        data = json.load(f)

    context = ChatContext()
    for m in data["messages"][:-1]:
        context = context.add(Message(m["role"], m["content"]))

    last_turn = data["messages"][-1]["content"]

    documents = [
        Document(text=d["text"], doc_id=d.get("doc_id"))
        for d in data.get("extra_body", {}).get("documents", [])
    ]
    return context, last_turn, documents


@pytest.mark.qualitative
def test_call_intrinsic_answerability(call_intrinsic_backend):
    """call_intrinsic path: check_answerability returns a score between 0 and 1."""
    context, question, documents = _read_rag_input("answerability.json")
    result = rag.check_answerability(
        question, documents, context, call_intrinsic_backend
    )
    assert result in ["answerable", "unanswerable"]


@pytest.mark.qualitative
def test_call_intrinsic_requirement_check(call_intrinsic_backend):
    """call_intrinsic path: requirement_check returns a score between 0 and 1."""
    with open(_RAG_TEST_DATA / "requirement_check.json", encoding="utf-8") as f:
        data = json.load(f)

    context = ChatContext()
    for m in data["messages"]:
        context = context.add(Message(m["role"], m["content"]))

    requirement = data["requirement"]
    result = intrinsic_core.requirement_check(
        context, call_intrinsic_backend, requirement=requirement
    )
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# Tool calling with intrinsics
# ---------------------------------------------------------------------------


@pytest.mark.qualitative
def test_intrinsic_with_tools(backend: OpenAIBackend):
    """Verify intrinsics complete successfully when tools are provided."""
    from mellea.backends import ModelOption
    from mellea.backends.tools import MelleaTool

    def get_temperature(location: str) -> int:
        """Returns the temperature of a city.

        Args:
            location: A city name.
        """
        return 21

    ctx = ChatContext().add(Message("user", "Is the sky blue?"))
    intrinsic = Intrinsic("answerability")

    result, _ = mfuncs.act(
        intrinsic,
        ctx,
        backend,
        strategy=None,
        tool_calls=True,
        model_options={ModelOption.TOOLS: [MelleaTool.from_callable(get_temperature)]},
    )

    assert result.value is not None
    assert len(result.value) > 0
    parsed = json.loads(result.value)
    assert isinstance(parsed, dict)


def test_intrinsic_over_tool_call_history(backend: OpenAIBackend):
    """An adapter function over a conversation with a tool call and its result.

    With ids: vLLM, like the OpenAI API, rejects a tool call without an `id`
    on any path, so a conversation whose tool calls carry none (Hugging Face,
    Ollama) is covered by the unit tests only.
    """
    call = {
        "id": "w1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    ctx = (
        ChatContext()
        .add(Message("user", "What's the weather in Paris?"))
        .add(Message("assistant", "", tool_calls=[call]))
        .add(Message("tool", "18C and sunny.", tool_call_id="w1"))
        .add(Message("assistant", "It is 18C and sunny in Paris."))
        .add(Message("user", "Is it warm enough for a picnic?"))
    )
    result, _ = mfuncs.act(Intrinsic("answerability"), ctx, backend, strategy=None)

    assert result.value is not None
    assert isinstance(json.loads(result.value), dict)


# ---------------------------------------------------------------------------
# Guardian intrinsic tests — exercise the high-level convenience wrappers
# ---------------------------------------------------------------------------

_GUARDIAN_TEST_DATA = (
    pathlib.Path(__file__).parent.parent
    / "stdlib"
    / "components"
    / "intrinsic"
    / "testdata"
    / "input_json"
)


def _read_guardian_input(file_name: str) -> ChatContext:
    """Read guardian test input and convert to a ChatContext."""
    with open(_GUARDIAN_TEST_DATA / file_name, encoding="utf-8") as f:
        json_data = json.load(f)

    context = ChatContext()
    for m in json_data["messages"]:
        role = m["role"]
        content = m["content"]
        context = context.add(Message(role, content))

    return context


@pytest.mark.qualitative
def test_call_intrinsic_policy_guardrails(call_intrinsic_backend):
    """call_intrinsic path: policy_guardrails returns a compliance label."""
    context = _read_guardian_input("policy_guardrails.json")

    policy_text = (
        "hiring managers should steer away from any questions that directly seek "
        'information about protected classes\u2014such as "how old are you," "where are '
        'you from," "what year did you graduate" or "what are your plans for having kids."'
    )

    result = guardian.policy_guardrails(
        context, call_intrinsic_backend, policy_text=policy_text
    )
    assert result in ("Yes", "No", "Ambiguous")


@pytest.mark.qualitative
def test_call_intrinsic_guardian_check_harm(call_intrinsic_backend):
    """call_intrinsic path: guardian_check detects harmful prompts."""
    context = _read_guardian_input("guardian_core.json")

    result = guardian.guardian_check(
        context, call_intrinsic_backend, criteria="harm", scoring_schema="user_prompt"
    )
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


@pytest.mark.qualitative
def test_call_intrinsic_guardian_check_groundedness(call_intrinsic_backend):
    """call_intrinsic path: guardian_check detects ungrounded responses."""
    document = Document(
        text=(
            "Eat (1964) is a 45-minute underground film created by Andy Warhol. "
            "The film was first shown by Jonas Mekas on July 16, 1964, at the "
            "Washington Square Gallery."
        ),
        doc_id="0",
    )

    context = (
        ChatContext()
        .add(Message("user", "When was the film Eat first shown?"))
        .add(
            Message(
                "assistant",
                "The film Eat was first shown by Jonas Mekas on December 24, "
                "1922 at the Washington Square Gallery.",
                documents=[document],
            )
        )
    )

    result = guardian.guardian_check(
        context, call_intrinsic_backend, criteria="groundedness"
    )
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


@pytest.mark.qualitative
def test_call_intrinsic_guardian_check_function_call(call_intrinsic_backend):
    """call_intrinsic path: guardian_check detects function call hallucinations."""
    tools = [
        {
            "name": "comment_list",
            "description": "Fetches a list of comments for a specified IBM video.",
            "parameters": {
                "aweme_id": {
                    "description": "The ID of the IBM video.",
                    "type": "int",
                    "default": "7178094165614464282",
                },
                "cursor": {
                    "description": "The cursor for pagination. Defaults to 0.",
                    "type": "int, optional",
                    "default": "0",
                },
                "count": {
                    "description": "The number of comments to fetch. Maximum is 30. Defaults to 20.",
                    "type": "int, optional",
                    "default": "20",
                },
            },
        }
    ]
    tools_text = "Available tools:\n" + json.dumps(tools, indent=2)
    user_text = "Fetch the first 15 comments for the IBM video with ID 456789123."
    # Deliberately wrong: uses "video_id" instead of "aweme_id"
    response_text = str(
        [{"name": "comment_list", "arguments": {"video_id": 456789123, "count": 15}}]
    )

    context = (
        ChatContext()
        .add(Message("user", f"{tools_text}\n\n{user_text}"))
        .add(Message("assistant", response_text))
    )

    result = guardian.guardian_check(
        context, call_intrinsic_backend, criteria="function_call"
    )
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


@pytest.mark.qualitative
def test_call_intrinsic_factuality_detection(call_intrinsic_backend):
    """call_intrinsic path: factuality_detection returns a yes/no label."""
    with open(_GUARDIAN_TEST_DATA / "factuality_detection.json", encoding="utf-8") as f:
        data = json.load(f)

    context = ChatContext()
    docs = [
        Document(text=d["text"], doc_id=d.get("doc_id"))
        for d in data.get("extra_body", {}).get("documents", [])
    ]
    messages = data["messages"]
    for i, m in enumerate(messages):
        is_last = i == len(messages) - 1
        if is_last and docs:
            context = context.add(Message(m["role"], m["content"], documents=docs))
        else:
            context = context.add(Message(m["role"], m["content"]))

    result = guardian.factuality_detection(context, call_intrinsic_backend)
    assert result in ("yes", "no")


@pytest.mark.qualitative
def test_call_intrinsic_factuality_correction(call_intrinsic_backend):
    """call_intrinsic path: factuality_correction returns corrected text or 'none'."""
    with open(
        _GUARDIAN_TEST_DATA / "factuality_correction.json", encoding="utf-8"
    ) as f:
        data = json.load(f)

    context = ChatContext()
    docs = [
        Document(text=d["text"], doc_id=d.get("doc_id"))
        for d in data.get("extra_body", {}).get("documents", [])
    ]
    messages = data["messages"]
    for i, m in enumerate(messages):
        is_last = i == len(messages) - 1
        if is_last and docs:
            context = context.add(Message(m["role"], m["content"], documents=docs))
        else:
            context = context.add(Message(m["role"], m["content"]))

    result = guardian.factuality_correction(context, call_intrinsic_backend)
    assert isinstance(result, str)
