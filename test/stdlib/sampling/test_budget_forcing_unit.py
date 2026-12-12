# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `BudgetForcingSamplingStrategy` context and option handling.

These use an `OllamaModelBackend` whose server checks and raw generation are
stubbed out, so no Ollama server is needed.
"""

from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

import pytest

from mellea.backends.ollama import OllamaModelBackend
from mellea.core import (
    CBlock,
    Component,
    Context,
    GenerateLog,
    ModelOutputThunk,
    Requirement,
    ValidationResult,
)
from mellea.stdlib.components import Instruction, Message
from mellea.stdlib.context import ChatContext
from mellea.stdlib.sampling.budget_forcing import BudgetForcingSamplingStrategy
from mellea.stdlib.session import MelleaSession


class _RecordingOllama(OllamaModelBackend):
    """Ollama backend whose raw endpoint returns canned text and records each call."""

    def __init__(self, reply: str = "</think> The answer is 4.") -> None:
        with (
            patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
            patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
        ):
            super().__init__(model_id="granite4:micro")
        self.reply = reply
        self.prompts: list[str] = []
        self.contexts: list[Context] = []
        self.options: list[dict] = []

    async def _generate_from_raw(
        self,
        actions: Sequence[Component | CBlock],
        ctx: Context,
        *,
        format: Any = None,
        model_options: dict | None = None,
        tool_calls: bool = False,
    ) -> tuple[list[ModelOutputThunk], dict | None]:
        self.prompts.append(self.formatter.print(actions[0]))
        self.contexts.append(ctx)
        self.options.append(dict(model_options or {}))
        mot = ModelOutputThunk(value=self.reply)
        mot.generation.usage = {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
        }
        mot._generate_log = GenerateLog()
        return [mot], None


def _strategy(**kwargs: Any) -> BudgetForcingSamplingStrategy:
    kwargs.setdefault("think_max_tokens", 16)
    kwargs.setdefault("requirements", None)
    return BudgetForcingSamplingStrategy(**kwargs)


def test_session_context_records_the_budget_forcing_turn() -> None:
    """The instruction and the generated answer are appended to the session context."""
    backend = _RecordingOllama()
    m = MelleaSession(backend, ctx=ChatContext())

    out = m.instruct("What is 2+2?", strategy=_strategy())

    turns = m.ctx.as_list()
    assert len(turns) == 2
    assert isinstance(turns[0], Instruction)
    assert turns[1] is out


def test_sampling_result_context_ends_with_the_selected_output() -> None:
    """`SamplingResult.result_ctx` ends with the action and the chosen output."""
    backend = _RecordingOllama()
    m = MelleaSession(backend, ctx=ChatContext())

    res = m.instruct(
        "What is 2+2?",
        strategy=_strategy(loop_budget=2),
        requirements=[
            Requirement("always fails", validation_fn=lambda _: ValidationResult(False))
        ],
        return_sampling_results=True,
    )

    assert not res.success
    for gen, ctx in zip(res.sample_generations, res.sample_contexts, strict=True):
        assert ctx.last_output() is gen
    assert len(m.ctx.as_list()) == 2


def test_retry_passes_the_repaired_context_to_the_raw_call() -> None:
    """The repaired context is passed through to the raw call."""
    backend = _RecordingOllama()
    repaired_ctx = ChatContext().add(Message("user", "repair note"))

    class _ContextRepair(BudgetForcingSamplingStrategy):
        @staticmethod
        def repair(old_ctx, new_ctx, past_actions, past_results, past_val):  # type: ignore[override]
            return past_actions[-1], repaired_ctx

    strategy = _ContextRepair(think_max_tokens=None, loop_budget=2, requirements=None)
    m = MelleaSession(backend, ctx=ChatContext())
    m.instruct(
        "What is 2+2?",
        strategy=strategy,
        requirements=[
            Requirement("always fails", validation_fn=lambda _: ValidationResult(False))
        ],
    )

    # think_max_tokens=None skips the thinking pass: one raw call per attempt.
    assert len(backend.contexts) == 2
    assert backend.contexts[1] is repaired_ctx


def test_begin_response_token_reaches_the_answer_prompt() -> None:
    """The configured `begin_response_token` is inserted before the answer pass."""
    backend = _RecordingOllama(reply="thinking done")
    m = MelleaSession(backend, ctx=ChatContext())

    m.instruct("What is 2+2?", strategy=_strategy(begin_response_token="<response>"))

    # First raw call is the thinking pass, the last one is the answer pass.
    assert "<response>" not in backend.prompts[0]
    assert "<response>" in backend.prompts[-1]


def test_caller_model_options_are_not_mutated() -> None:
    """The token budget bookkeeping does not leak into the caller's options dict."""
    backend = _RecordingOllama()
    m = MelleaSession(backend, ctx=ChatContext())
    options = {"temperature": 0.1}

    m.instruct("What is 2+2?", strategy=_strategy(), model_options=options)

    assert options == {"temperature": 0.1}
    # The budget still reaches the backend for the thinking pass.
    assert backend.options[0]["n"] == 1


if __name__ == "__main__":
    pytest.main([__file__])
