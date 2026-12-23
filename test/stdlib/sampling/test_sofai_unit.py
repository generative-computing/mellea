# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SOFAI sampling strategy pure static helpers — no backend required.

Covers _extract_action_prompt, _parse_judgment, _extract_feedback, _select_best_attempt.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mellea.core import Backend, Requirement, ValidationResult
from mellea.stdlib.components import Instruction, Message
from mellea.stdlib.context import ChatContext
from mellea.stdlib.sampling.sofai import SOFAISamplingStrategy

# --- _parse_judgment ---


def test_parse_judgment_yes():
    assert SOFAISamplingStrategy._parse_judgment("Yes") is True


async def test_judge_wrapped_requirement_returns_real_validation_result():
    """The judge wrapping survives Requirement.validate instead of leaking a coroutine.

    _create_judge_validate_function produces an async validation_fn; before the
    fix, Requirement.validate returned its coroutine un-awaited, so the S1/S2
    success checks read bool(coroutine) == True and every judge-backed run
    passed vacuously (#1728).
    """
    judge_verdict = ValidationResult(False, reason="Requirement not satisfied.")
    strategy = SOFAISamplingStrategy(
        MagicMock(spec=Backend),
        MagicMock(spec=Backend),
        judge_backend=MagicMock(spec=Backend),
    )
    original = Requirement(description="must contain xylophone")

    with patch.object(
        SOFAISamplingStrategy,
        "_validate_with_judge_backend",
        new=AsyncMock(return_value=judge_verdict),
    ):
        wrapped = strategy._prepare_requirements_for_validation([original])[0]
        result = await wrapped.validate(None, ChatContext())

    assert isinstance(result, ValidationResult), (
        f"expected a ValidationResult, got {type(result)}"
    )
    assert not result.as_bool()
    assert result.reason == "Requirement not satisfied."


def test_parse_judgment_yes_with_explanation():
    assert SOFAISamplingStrategy._parse_judgment("Yes, the output is correct.") is True


def test_parse_judgment_no():
    assert SOFAISamplingStrategy._parse_judgment("No") is False


def test_parse_judgment_no_with_explanation():
    assert (
        SOFAISamplingStrategy._parse_judgment(
            "No, it needs improvement.\nDetails here."
        )
        is False
    )


def test_parse_judgment_yes_in_first_line():
    assert SOFAISamplingStrategy._parse_judgment("The answer is yes") is True


def test_parse_judgment_no_match_defaults_false():
    assert SOFAISamplingStrategy._parse_judgment("Maybe, hard to tell") is False


def test_parse_judgment_whitespace_stripped():
    assert SOFAISamplingStrategy._parse_judgment("  Yes  ") is True


def test_parse_judgment_case_insensitive():
    assert SOFAISamplingStrategy._parse_judgment("YES") is True


# --- _extract_feedback ---


def test_extract_feedback_with_tags():
    text = "Some preamble. <feedback>Fix the grammar.</feedback> More text."
    assert SOFAISamplingStrategy._extract_feedback(text) == "Fix the grammar."


def test_extract_feedback_no_tags():
    text = "Just plain feedback text."
    assert SOFAISamplingStrategy._extract_feedback(text) == "Just plain feedback text."


def test_extract_feedback_multiline():
    text = "<feedback>\nLine 1\nLine 2\n</feedback>"
    result = SOFAISamplingStrategy._extract_feedback(text)
    assert "Line 1" in result
    assert "Line 2" in result


def test_extract_feedback_case_insensitive_tags():
    text = "<FEEDBACK>Fix it.</FEEDBACK>"
    assert SOFAISamplingStrategy._extract_feedback(text) == "Fix it."


def test_extract_feedback_strips_whitespace():
    text = "  some feedback  "
    assert SOFAISamplingStrategy._extract_feedback(text) == "some feedback"


# --- _extract_action_prompt ---


def test_extract_action_prompt_message():
    msg = Message("user", "What is 2+2?")
    assert SOFAISamplingStrategy._extract_action_prompt(msg) == "What is 2+2?"


def test_extract_action_prompt_instruction():
    ins = Instruction(description="Summarise the text")
    result = SOFAISamplingStrategy._extract_action_prompt(ins)
    assert result == "Summarise the text"


def test_extract_action_prompt_format_for_llm_str():
    """Component whose format_for_llm returns a plain string."""
    from mellea.core import CBlock, Component, ModelOutputThunk

    class _StrComponent(Component[str]):
        def parts(self):
            return []

        def format_for_llm(self) -> str:
            return "plain text repr"

        def _parse(self, computed: ModelOutputThunk) -> str:
            return ""

    result = SOFAISamplingStrategy._extract_action_prompt(_StrComponent())
    assert result == "plain text repr"


def test_extract_action_prompt_cblock():
    """A bare CBlock action yields its value, not a `CBlock(...)` repr.

    SOFAI has no repair semantics for non-Component actions (they carry through
    as opaque spans), but the S2 "best_attempt" prompt must still embed the
    action's content rather than its Python repr. See issue #1439.
    """
    from mellea.core import CBlock

    result = SOFAISamplingStrategy._extract_action_prompt(CBlock("solve for x"))
    assert result == "solve for x"


def test_extract_action_prompt_model_output_thunk():
    """A bare ModelOutputThunk action yields its value, not a repr."""
    from mellea.core import ModelOutputThunk

    result = SOFAISamplingStrategy._extract_action_prompt(
        ModelOutputThunk(value="prior generation")
    )
    assert result == "prior generation"


# --- _select_best_attempt ---


def _vr(passed: bool) -> ValidationResult:
    return ValidationResult(result=passed)


def test_select_best_attempt_picks_most_passing():
    r = Requirement(description="r")
    val = [
        [(r, _vr(True)), (r, _vr(False))],  # 1 pass
        [(r, _vr(True)), (r, _vr(True))],  # 2 pass — best
        [(r, _vr(False)), (r, _vr(False))],  # 0 pass
    ]
    assert SOFAISamplingStrategy._select_best_attempt(val) == 1


def test_select_best_attempt_tie_prefers_later():
    r = Requirement(description="r")
    val = [
        [(r, _vr(True))],  # 1 pass
        [(r, _vr(True))],  # 1 pass — tie, but later → preferred
    ]
    assert SOFAISamplingStrategy._select_best_attempt(val) == 1


def test_select_best_attempt_single():
    r = Requirement(description="r")
    val = [[(r, _vr(False))]]
    assert SOFAISamplingStrategy._select_best_attempt(val) == 0


# --- repair() / S2 feedback (issue #1497) ---


def test_repair_includes_description_when_reason_is_generic():
    """A generic validator reason must not suppress the requirement description."""
    from mellea.stdlib.context import ChatContext

    req = Requirement(description="Response must be fewer than 100 words")
    past_val = [
        [(req, ValidationResult(result=False, reason="Requirement not satisfied."))]
    ]
    action, _ = SOFAISamplingStrategy.repair(
        ChatContext(), ChatContext(), [], [], past_val
    )
    assert isinstance(action, Message)
    assert "Response must be fewer than 100 words" in action.content
    assert "Requirement not satisfied." not in action.content


def test_repair_appends_meaningful_reason_as_detail():
    """A meaningful validator reason is appended alongside the description."""
    from mellea.stdlib.context import ChatContext

    req = Requirement(description="Response must be fewer than 100 words")
    past_val = [
        [(req, ValidationResult(result=False, reason="The response was 150 words."))]
    ]
    action, _ = SOFAISamplingStrategy.repair(
        ChatContext(), ChatContext(), [], [], past_val
    )
    assert isinstance(action, Message)
    assert "Response must be fewer than 100 words" in action.content
    assert "(detail: The response was 150 words.)" in action.content


def test_repair_renders_placeholder_for_missing_description():
    """A None description renders as [no description], not the literal None."""
    from mellea.stdlib.context import ChatContext

    req = Requirement(description=None)
    past_val = [
        [(req, ValidationResult(result=False, reason="Requirement not satisfied."))]
    ]
    action, _ = SOFAISamplingStrategy.repair(
        ChatContext(), ChatContext(), [], [], past_val
    )
    assert isinstance(action, Message)
    assert "* [no description]" in action.content


def test_repair_skips_detail_when_reason_equals_description():
    """A bare yes/no judge sets reason to the description; it must not repeat."""
    from mellea.stdlib.context import ChatContext

    req = Requirement(description="Response must be fewer than 100 words")
    past_val = [
        [
            (
                req,
                ValidationResult(
                    result=False, reason="Response must be fewer than 100 words"
                ),
            )
        ]
    ]
    action, _ = SOFAISamplingStrategy.repair(
        ChatContext(), ChatContext(), [], [], past_val
    )
    assert isinstance(action, Message)
    assert action.content.count("Response must be fewer than 100 words") == 1


def test_s2_best_attempt_feedback_includes_description_when_reason_is_generic():
    """The S2 best-attempt prompt keeps the description under a generic reason."""
    from unittest.mock import MagicMock

    from mellea.core import Backend, ComputedModelOutputThunk, ModelOutputThunk
    from mellea.stdlib.context import ChatContext

    strategy = SOFAISamplingStrategy(MagicMock(spec=Backend), MagicMock(spec=Backend))
    req = Requirement(description="State the opening time.")
    scores = [
        [(req, ValidationResult(result=False, reason="Requirement not satisfied."))]
    ]
    results = [
        ComputedModelOutputThunk(ModelOutputThunk(value="The museum opens at 9am."))
    ]
    action, _ = strategy._prepare_s2_context(
        "best_attempt",
        Message("user", "State the museum's opening time."),
        ChatContext(),
        ChatContext(),
        Message("user", "prior"),
        results,
        scores,
        1,
    )
    assert isinstance(action, Message)
    assert "State the opening time." in action.content
    assert "Requirement not satisfied." not in action.content


def test_s2_best_attempt_renders_placeholder_for_missing_description():
    """The S2 best-attempt prompt renders [no description] for a None description."""
    from unittest.mock import MagicMock

    from mellea.core import Backend, ComputedModelOutputThunk, ModelOutputThunk
    from mellea.stdlib.context import ChatContext

    strategy = SOFAISamplingStrategy(MagicMock(spec=Backend), MagicMock(spec=Backend))
    req = Requirement(description=None)
    scores = [
        [(req, ValidationResult(result=False, reason="Requirement not satisfied."))]
    ]
    results = [
        ComputedModelOutputThunk(ModelOutputThunk(value="The museum opens at 9am."))
    ]
    action, _ = strategy._prepare_s2_context(
        "best_attempt",
        Message("user", "State the museum's opening time."),
        ChatContext(),
        ChatContext(),
        Message("user", "prior"),
        results,
        scores,
        1,
    )
    assert isinstance(action, Message)
    assert "- [no description]" in action.content


def test_s2_best_attempt_skips_detail_when_reason_equals_description():
    """The S2 best-attempt prompt does not duplicate a description-valued reason."""
    from unittest.mock import MagicMock

    from mellea.core import Backend, ComputedModelOutputThunk, ModelOutputThunk
    from mellea.stdlib.context import ChatContext

    strategy = SOFAISamplingStrategy(MagicMock(spec=Backend), MagicMock(spec=Backend))
    req = Requirement(description="State the opening time.")
    scores = [[(req, ValidationResult(result=False, reason="State the opening time."))]]
    results = [
        ComputedModelOutputThunk(ModelOutputThunk(value="The museum opens at 9am."))
    ]
    action, _ = strategy._prepare_s2_context(
        "best_attempt",
        Message("user", "State the museum's opening time."),
        ChatContext(),
        ChatContext(),
        Message("user", "prior"),
        results,
        scores,
        1,
    )
    assert isinstance(action, Message)
    assert action.content.count("State the opening time.") == 1


def test_sofai_repair_requires_chat_context():
    """SOFAISamplingStrategy.repair() raises TypeError for non-ChatContext inputs."""
    from mellea.stdlib.context import SimpleContext

    with pytest.raises(TypeError, match="SimpleContext"):
        SOFAISamplingStrategy.repair(ChatContext(), SimpleContext(), [], [], [[]])


async def test_sofai_sample_requires_chat_context_before_generation():
    """SOFAISamplingStrategy.sample() raises TypeError up front for non-ChatContext."""
    from mellea.stdlib.context import SimpleContext

    s1 = MagicMock(spec=Backend)
    s2 = MagicMock(spec=Backend)
    strategy = SOFAISamplingStrategy(s1, s2, loop_budget=2)

    with pytest.raises(TypeError) as exc_info:
        await strategy.sample(
            action=Instruction(description="x"),
            context=SimpleContext(),
            backend=s1,
            requirements=[],
            show_progress=False,
        )

    assert "SOFAISamplingStrategy" in str(exc_info.value)
    assert "SimpleContext" in str(exc_info.value)
    assert "ChatContext" in str(exc_info.value)
    s1.generate_from_context.assert_not_called()
    s2.generate_from_context.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
