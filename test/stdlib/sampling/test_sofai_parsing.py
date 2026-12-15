# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""SOFAI results are parsed against the caller's action, not the repair prompt.

Uses `OllamaModelBackend` with the server checks and chat client mocked, so the
backend's own parsing path runs without an Ollama server.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import ollama
import pytest

from mellea import generative
from mellea.backends.ollama import OllamaModelBackend
from mellea.core import CBlock, Context, Requirement, ValidationResult
from mellea.stdlib.components.genstub import RequirementsNotMetWarning
from mellea.stdlib.context import ChatContext
from mellea.stdlib.sampling import MultiTurnStrategy
from mellea.stdlib.sampling.sofai import SOFAISamplingStrategy
from mellea.stdlib.session import MelleaSession


def _reply(text: str) -> ollama.ChatResponse:
    return ollama.ChatResponse(
        model="test",
        created_at=None,
        message=ollama.Message(role="assistant", content=text),
        done=True,
        prompt_eval_count=1,
        eval_count=1,
    )


def _backend(model_id: str) -> OllamaModelBackend:
    with (
        patch.object(OllamaModelBackend, "_check_ollama_server", return_value=True),
        patch.object(OllamaModelBackend, "_pull_ollama_model", return_value=True),
    ):
        return OllamaModelBackend(model_id=model_id)


@pytest.fixture
def chat_replies() -> Iterator[AsyncMock]:
    """Patch every Ollama backend's async client; set `side_effect` to the replies."""
    client = MagicMock()
    client.chat = AsyncMock()
    with patch.object(
        OllamaModelBackend,
        "_async_client",
        new_callable=PropertyMock,
        return_value=client,
    ):
        yield client.chat


@generative
def add(a: int, b: int) -> int: ...


def _last_value(ctx: Context) -> str | None:
    """The value of the reply being validated."""
    last = ctx.last_output()
    assert last is not None
    return last.value


def _result_is_four() -> Requirement:
    return Requirement(
        "The result must be 4.",
        validation_fn=lambda ctx: ValidationResult(
            '"result": 4' in str(_last_value(ctx))
        ),
    )


def test_generative_result_after_s1_repair_has_the_declared_type(
    chat_replies: AsyncMock,
) -> None:
    """An S1 attempt that follows a repair message still parses to an `int`."""
    chat_replies.side_effect = [_reply('{"result": 5}'), _reply('{"result": 4}')]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    out = add(
        m,
        a=2,
        b=2,
        requirements=[_result_is_four()],
        strategy=SOFAISamplingStrategy(s1, s2, loop_budget=3),
    )

    assert out == 4
    assert type(out) is int


def test_generative_result_from_s2_has_the_declared_type(
    chat_replies: AsyncMock,
) -> None:
    """The `best_attempt` S2 prompt is a Message; its result still parses to an `int`."""
    chat_replies.side_effect = [_reply('{"result": 5}'), _reply('{"result": 4}')]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    out = add(
        m,
        a=2,
        b=2,
        requirements=[_result_is_four()],
        strategy=SOFAISamplingStrategy(s1, s2, "best_attempt", loop_budget=1),
    )

    assert out == 4
    assert type(out) is int


def test_instruct_result_after_repair_parses_to_a_string(
    chat_replies: AsyncMock,
) -> None:
    """`instruct` keeps a `str` `parsed_repr` on a repaired attempt."""
    chat_replies.side_effect = [_reply("five"), _reply("four")]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    out = m.instruct(
        "Write the number four as a word.",
        requirements=[
            Requirement(
                "Must say four.",
                validation_fn=lambda ctx: ValidationResult(_last_value(ctx) == "four"),
            )
        ],
        strategy=SOFAISamplingStrategy(s1, s2, loop_budget=3),
    )

    assert out.parsed_repr == "four"


def test_unparsable_s2_output_is_returned_with_its_raw_value(
    chat_replies: AsyncMock,
) -> None:
    """A repaired or S2 reply that does not parse against the caller's component
    does not abort the call: SOFAI still returns the S2 attempt, as before."""
    chat_replies.side_effect = [
        _reply('{"result": 5}'),
        _reply("I think the answer is four."),
    ]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    with pytest.warns(RequirementsNotMetWarning):
        out = add(
            m,
            a=2,
            b=2,
            requirements=[_result_is_four()],
            strategy=SOFAISamplingStrategy(s1, s2, "best_attempt", loop_budget=1),
        )

    assert out == "I think the answer is four."


def _mentions_four() -> Requirement:
    """A lenient check that prose also passes, like an LLM judge might."""
    return Requirement(
        "The answer must be four.",
        validation_fn=lambda ctx: ValidationResult(
            "four" in str(_last_value(ctx)) or '"result": 4' in str(_last_value(ctx))
        ),
    )


def _sent_text(call) -> str:
    return " ".join(str(msg) for msg in call.kwargs["messages"])


def test_unparsable_reply_fails_the_attempt_even_if_requirements_pass(
    chat_replies: AsyncMock,
) -> None:
    """A repaired reply that passes the requirements but does not parse is a failed
    attempt: SOFAI repairs it with the parse error instead of returning a `str`
    from a function declared `-> int`."""
    chat_replies.side_effect = [
        _reply('{"result": 5}'),
        _reply("The answer is four."),
        _reply('{"result": 4}'),
    ]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    out = add(
        m,
        a=2,
        b=2,
        requirements=[_mentions_four()],
        strategy=SOFAISamplingStrategy(s1, s2, loop_budget=3),
    )

    assert out == 4
    assert type(out) is int
    assert chat_replies.await_count == 3
    assert "Invalid JSON" in _sent_text(chat_replies.await_args_list[2])


def test_multiturn_unparsable_reply_after_repair_is_a_failed_attempt(
    chat_replies: AsyncMock,
) -> None:
    """MultiTurnStrategy generates attempts 2+ from a feedback `Message`; a prose
    reply there used to raise `ComponentParseError`. It now fails the attempt and
    the next repair asks for the right format."""
    chat_replies.side_effect = [
        _reply('{"result": 5}'),
        _reply("The answer is four."),
        _reply('{"result": 4}'),
    ]
    backend = _backend("model")
    m = MelleaSession(backend, ctx=ChatContext())

    out = add(
        m,
        a=2,
        b=2,
        requirements=[_mentions_four()],
        strategy=MultiTurnStrategy(loop_budget=3),
    )

    assert out == 4
    assert type(out) is int
    assert chat_replies.await_count == 3
    assert "Invalid JSON" in _sent_text(chat_replies.await_args_list[2])


def test_cblock_action_keeps_the_raw_value_after_repair(
    chat_replies: AsyncMock,
) -> None:
    """A CBlock action has no parser, so a repaired attempt keeps the raw value."""
    chat_replies.side_effect = [_reply("five"), _reply("four")]
    s1, s2 = _backend("s1-model"), _backend("s2-model")
    m = MelleaSession(s1, ctx=ChatContext())

    out = m.act(
        CBlock("Write the number four as a word."),
        requirements=[
            Requirement(
                "Must say four.",
                validation_fn=lambda ctx: ValidationResult(_last_value(ctx) == "four"),
            )
        ],
        strategy=SOFAISamplingStrategy(s1, s2, loop_budget=3),
    )

    assert out.value == "four"
    assert out.parsed_repr == "four"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
