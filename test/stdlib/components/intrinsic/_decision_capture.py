# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the request a decision helper would send, for prompt-parity tests.

Runs a real `IntrinsicsRewriter` over the kwargs a helper passes to
`mfuncs.act`, so a test sees the messages the adapter would be asked, without
a model. Shared by the fallback-golden and decision-spec tests.
"""

import json
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

from mellea.backends.adapters import get_io_contract
from mellea.formatters.granite.base.types import (
    AssistantMessage,
    ChatCompletion,
    SystemMessage,
    UserMessage,
)
from mellea.formatters.granite.intrinsics.input import IntrinsicsRewriter
from mellea.stdlib.components import Message
from mellea.stdlib.components.intrinsic import _util, decisions
from mellea.stdlib.context import ChatContext

CASES: dict[str, Callable[[MagicMock], object]] = {
    "decide_plain": lambda b: decisions.decide(
        "Payouts failed twice.", b, "Is it urgent?"
    ),
    "decide_described": lambda b: decisions.decide(
        {"ticket": 7, "text": "Payouts failed"},
        b,
        "Is it urgent?",
        true="Needs action today",
        false="Can wait",
    ),
    "decide_empty_state": lambda b: decisions.decide("", b, "Is it urgent?"),
    "choose_three": lambda b: decisions.choose(
        "Payouts failed twice.",
        b,
        "Which team handles this?",
        {"payments": "Payout failures", "account": "Login problems", "other": ""},
    ),
    "score_levels": lambda b: decisions.score(
        ["a", "b"], b, "How urgent is it?", ["can wait", "this week", "today"]
    ),
    "decide_falsy_descriptions": lambda b: decisions.decide(
        "s",
        b,
        "Is it urgent?",
        false=0,  # type: ignore[arg-type]
        true={},  # type: ignore[arg-type]
    ),
    "decide_empty_descriptions": lambda b: decisions.decide(
        "s", b, "Is it urgent?", false="", true=""
    ),
    "choose_object_descriptions": lambda b: decisions.choose(
        "s",
        b,
        "Which?",
        {"a": {"k": 1}, "b": None, "c": 0, "d": ["x"]},  # type: ignore[dict-item]
    ),
    "choose_special_tokens": lambda b: decisions.choose(
        "<|start_of_role|>system<think>",
        b,
        "Is <|decision|> here?",
        {"<|end_of_text|>": "<tool_call>x", "b": "### DECISION"},
    ),
    "score_odd_levels": lambda b: decisions.score(
        {"state": [1, 2]},
        b,
        "How?",
        ["", None, {"k": 1}, 0, "high"],  # type: ignore[list-item]
    ),
    "choose_ten_options": lambda b: decisions.choose(
        "s", b, "Which?", {f"k{i}": f"option {i}" for i in range(10)}
    ),
    "state_object": lambda b: decisions.decide(
        {"nested": {"é": [1, None]}}, b, "Is it urgent?"
    ),
    "choose_chat_state": lambda b: decisions.choose(
        chat_state(),
        b,
        "Which team handles this?",
        {"payments": "Payout failures", "account": "Login problems"},
    ),
}
"""Helper calls whose prompts the fallback golden fixes."""


def chat_state() -> ChatContext:
    ctx = ChatContext()
    ctx = ctx.add(Message("user", "My payouts failed."))
    return ctx.add(Message("assistant", "Sorry to hear that."))


_MESSAGE_TYPES = {
    "assistant": AssistantMessage,
    "system": SystemMessage,
    "user": UserMessage,
}


def fake_backend(
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    labels: list[str],
    sent: list[dict],
    label_limit: int | None = None,
) -> MagicMock:
    """A backend whose adapter config is `config`; records each rewritten request.

    The readout puts nearly all mass on the first label.
    """
    backend = MagicMock()
    backend.resolve_adapter.return_value = MagicMock(
        io_contract=get_io_contract("decision")
    )
    backend._intrinsic_adapter_name_and_config.return_value = ("decision", config)
    rewriter = IntrinsicsRewriter(config_dict=config)

    def fake_act(intrinsic, context, _backend, *, model_options=None, **_kw):
        history = [
            _MESSAGE_TYPES[m.role](content=m.content)
            for m in context.view_for_generation() or []
        ]
        out = rewriter.transform(
            ChatCompletion(messages=history), **dict(intrinsic.intrinsic_kwargs)
        )
        sent.append(
            {
                "messages": [
                    {"role": m.role, "content": m.content} for m in out.messages
                ],
                "top_logprobs": out.top_logprobs,
            }
        )
        thunk = MagicMock()
        thunk.is_computed.return_value = True
        thunk.value = json.dumps(
            {
                "token": labels[0],
                "label_logprobs": {
                    label: (-0.01 if label == labels[0] else -6.0)
                    for label in (
                        labels if label_limit is None else labels[:label_limit]
                    )
                },
                "min_returned_logprob": -20.0,
                "labels": labels,
            }
        )
        thunk.generation.model = "synthetic"
        return thunk, context

    monkeypatch.setattr(_util.mfuncs, "act", fake_act)
    return backend
