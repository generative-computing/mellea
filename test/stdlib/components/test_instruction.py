# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Instruction component — init, jinja rendering, copy/repair, parts, format."""

import base64
from copy import deepcopy

import pytest

from mellea.backends.dummy import DummyBackend
from mellea.core import (
    AudioBlock,
    AudioUrlBlock,
    CBlock,
    GenerateLog,
    ImageBlock,
    ImageUrlBlock,
    ModelOutputThunk,
    Requirement,
    TemplateRepresentation,
)
from mellea.stdlib.components.instruction import Instruction
from mellea.stdlib.session import MelleaSession

# --- basic init ---


def test_init_minimal():
    ins = Instruction(description="summarise the text")
    assert ins._description is not None
    assert str(ins._description) == "summarise the text"
    assert ins._requirements == []
    assert ins._icl_examples == []
    assert ins._grounding_context == {}
    assert ins._repair_string is None


def test_init_no_args():
    ins = Instruction()
    assert ins._description is None
    assert ins._requirements == []


def test_init_converts_string_description_to_cblock():
    ins = Instruction(description="hello")
    assert isinstance(ins._description, CBlock)


def test_init_accepts_cblock_description():
    cb = CBlock("already a block")
    ins = Instruction(description=cb)
    assert ins._description is cb


def test_init_string_requirements_converted():
    ins = Instruction(requirements=["must be concise", "must be accurate"])
    assert len(ins._requirements) == 2
    for r in ins._requirements:
        assert isinstance(r, Requirement)


def test_init_requirement_objects_preserved():
    r = Requirement(description="no profanity")
    ins = Instruction(requirements=[r])
    assert ins._requirements[0].description == "no profanity"


def test_init_grounding_context_strings_blockified():
    ins = Instruction(grounding_context={"doc1": "some content"})
    assert isinstance(ins._grounding_context["doc1"], CBlock)


def test_init_prefix_converted():
    ins = Instruction(prefix="Answer:")
    assert isinstance(ins._prefix, CBlock)


def test_init_output_prefix_raises():
    """output_prefix is currently unsupported; should raise AssertionError."""
    with pytest.raises(
        AssertionError, match="output_prefix is not currently supported"
    ):
        Instruction(user_variables={"x": "y"}, output_prefix="Result:")


# --- apply_user_dict_from_jinja ---


def test_jinja_simple_substitution():
    result = Instruction.apply_user_dict_from_jinja(
        {"name": "world"}, "Hello {{ name }}!"
    )
    assert result == "Hello world!"


def test_jinja_multiple_variables():
    result = Instruction.apply_user_dict_from_jinja(
        {"a": "foo", "b": "bar"}, "{{ a }} and {{ b }}"
    )
    assert result == "foo and bar"


def test_jinja_missing_variable_renders_empty():
    result = Instruction.apply_user_dict_from_jinja({}, "Hello {{ name }}!")
    assert result == "Hello !"


def test_jinja_no_variables():
    result = Instruction.apply_user_dict_from_jinja({}, "plain string")
    assert result == "plain string"


# --- user_variables applied to fields ---


def test_user_variables_applied_to_description():
    ins = Instruction(
        description="Task: {{ task }}", user_variables={"task": "translate"}
    )
    assert str(ins._description) == "Task: translate"


def test_user_variables_applied_to_prefix():
    ins = Instruction(
        prefix="{{ prefix_word }}:", user_variables={"prefix_word": "Answer"}
    )
    assert str(ins._prefix) == "Answer:"


def test_user_variables_applied_to_requirements():
    ins = Instruction(
        requirements=["must be in {{ lang }}"], user_variables={"lang": "French"}
    )
    assert ins._requirements[0].description == "must be in French"


def test_user_variables_applied_to_icl_examples():
    ins = Instruction(icl_examples=["Example: {{ ex }}"], user_variables={"ex": "blue"})
    assert str(ins._icl_examples[0]) == "Example: blue"


def test_user_variables_applied_to_grounding_context():
    """Grounding documents are data: `{{ ref }}` is not substituted."""
    ins = Instruction(
        grounding_context={"doc": "See {{ ref }}"}, user_variables={"ref": "section 3"}
    )
    assert str(ins._grounding_context["doc"]) == "See {{ ref }}"


def test_user_variables_do_not_mutate_caller_collections():
    """Caller lists and dicts stay equal to a snapshot taken before the call."""
    grounding_context = {"doc": "See {{ ref }}"}
    requirement = Requirement(description="use {{ tone }}")
    requirements: list[Requirement | str] = ["must be in {{ lang }}", requirement]
    icl_examples = ["Example: {{ ex }}"]
    before = deepcopy(
        {
            "grounding_context": grounding_context,
            "requirement_text": [
                item if isinstance(item, str) else item.description
                for item in requirements
            ],
            "icl_examples": icl_examples,
        }
    )

    ins = Instruction(
        description="Task: {{ task }}",
        requirements=requirements,
        icl_examples=icl_examples,
        grounding_context=grounding_context,
        user_variables={
            "task": "translate",
            "lang": "French",
            "tone": "formal",
            "ex": "blue",
            "ref": "section 3",
        },
    )

    assert grounding_context == before["grounding_context"]
    assert icl_examples == before["icl_examples"]
    assert [
        item if isinstance(item, str) else item.description for item in requirements
    ] == before["requirement_text"]
    assert requirements[1] is requirement
    # Templating still applies to the copied description, requirements, and examples.
    assert str(ins._description) == "Task: translate"
    assert ins._requirements[0].description == "must be in French"
    assert ins._requirements[1].description == "use formal"
    assert str(ins._icl_examples[0]) == "Example: blue"


def test_grounding_documents_with_template_syntax_are_unchanged():
    """Jinja and Handlebars syntax in documents is passed through and does not raise."""
    documents = {
        "braces": "In Handlebars templates, write {{name}} to insert the user's name.",
        "partial": "Handlebars partials are included with {{> partialName}}.",
        "block": "{% if x %}yes{% endif %}",
    }
    ins = Instruction(
        description="Answer: {{ question }}",
        grounding_context=documents,
        user_variables={"question": "How?", "name": "Ada", "x": "1"},
    )
    assert str(ins._description) == "Answer: How?"
    for key, text in documents.items():
        assert str(ins._grounding_context[key]) == text


def test_user_variables_accept_cblock_grounding_document():
    """A `CBlock` grounding value is valid when `user_variables` is set."""
    document = CBlock("See {{ name }}")
    ins = Instruction(
        grounding_context={"doc": document}, user_variables={"name": "Ada"}
    )
    assert ins._grounding_context["doc"] is document
    assert str(ins._grounding_context["doc"]) == "See {{ name }}"


def test_user_variables_still_render_description_and_requirements():
    """`{{ var }}` in the description and in requirement strings is still rendered."""
    ins = Instruction(
        description="Translate {{ text }}",
        requirements=["must be in {{ lang }}"],
        prefix="{{ prefix_word }}:",
        user_variables={"text": "hello", "lang": "French", "prefix_word": "Answer"},
    )
    assert str(ins._description) == "Translate hello"
    assert ins._requirements[0].description == "must be in French"
    assert str(ins._prefix) == "Answer:"


class _LoggedDummyBackend(DummyBackend):
    """`DummyBackend` that stamps the `GenerateLog` synchronous `instruct` expects.

    `DummyBackend` returns an already-computed thunk, so the post-generation
    log that real backends attach never runs. `aact` asserts that log exists.
    """

    async def _generate_from_context(
        self, action, ctx, *, format=None, model_options=None, tool_calls=False
    ):
        mot, new_ctx = await super()._generate_from_context(
            action,
            ctx,
            format=format,
            model_options=model_options,
            tool_calls=tool_calls,
        )
        mot._generate_log = GenerateLog()
        return mot, new_ctx


def test_instruct_leaves_caller_grounding_context_unchanged():
    """`m.instruct` does not rewrite the caller's grounding documents."""
    grounding_context = {
        "doc0": "In Handlebars templates, write {{name}} to insert the user's name.",
        "doc1": "Handlebars partials are included with {{> partialName}}.",
    }
    original = deepcopy(grounding_context)
    session = MelleaSession(_LoggedDummyBackend(responses=None))
    session.instruct(
        "Using the documents, answer: {{ question }}",
        user_variables={"question": "How do I insert the user's name?"},
        grounding_context=grounding_context,
        strategy=None,
    )
    assert grounding_context == original
    instruction = next(
        item for item in session.ctx.as_list() if isinstance(item, Instruction)
    )
    shown = instruction.format_for_llm().args["grounding_context"]
    assert str(shown["doc0"]) == original["doc0"]
    assert str(shown["doc1"]) == original["doc1"]


def test_user_variables_description_must_be_string():
    with pytest.raises(AssertionError, match="description must be a string"):
        Instruction(description=CBlock("not a string"), user_variables={"x": "y"})


def test_user_variables_requirement_object_description_rendered():
    r = Requirement(description="must be in {{ lang }}")
    ins = Instruction(requirements=[r], user_variables={"lang": "Spanish"})
    assert ins._requirements[0].description == "must be in Spanish"


# --- parts() ---


def test_parts_includes_description():
    ins = Instruction(description="do something")
    parts = ins.parts()
    assert ins._description in parts


def test_parts_includes_requirements():
    r = Requirement(description="be concise")
    ins = Instruction(description="task", requirements=[r])
    assert r in ins.parts()


def test_parts_includes_grounding_context_values():
    ins = Instruction(grounding_context={"doc": "content"})
    parts = ins.parts()
    assert ins._grounding_context["doc"] in parts


def test_parts_includes_grounding_context_model_output_thunk():
    mot = ModelOutputThunk(value="retrieved context")
    ins = Instruction(grounding_context={"doc": mot})
    assert mot in ins.parts()


def test_parts_empty_instruction():
    ins = Instruction()
    # No description, no requirements, no grounding context
    assert ins.parts() == []


def test_parts_includes_icl_examples():
    ins = Instruction(icl_examples=["example 1"])
    parts = ins.parts()
    assert len(parts) == 1


# --- format_for_llm ---


def test_format_for_llm_returns_template_representation():
    ins = Instruction(description="do something")
    result = ins.format_for_llm()
    assert isinstance(result, TemplateRepresentation)


def test_format_for_llm_args_structure():
    ins = Instruction(description="task", requirements=["req 1"], icl_examples=["ex 1"])
    result = ins.format_for_llm()
    assert "description" in result.args
    assert "requirements" in result.args
    assert "icl_examples" in result.args
    assert "grounding_context" in result.args
    assert "repair" in result.args


def test_format_for_llm_check_only_req_excluded():
    r = Requirement(description="internal check", check_only=True)
    ins = Instruction(requirements=[r])
    result = ins.format_for_llm()
    assert r.description not in result.args["requirements"]


def test_format_for_llm_repair_is_none_by_default():
    ins = Instruction(description="task")
    result = ins.format_for_llm()
    assert result.args["repair"] is None


# --- copy_and_repair ---


def test_copy_and_repair_sets_repair_string():
    ins = Instruction(description="task", requirements=["be brief"])
    repaired = ins.copy_and_repair("requirement 'be brief' not met")
    assert repaired._repair_string == "requirement 'be brief' not met"


def test_copy_and_repair_does_not_mutate_original():
    ins = Instruction(description="task")
    _ = ins.copy_and_repair("failed")
    assert ins._repair_string is None


def test_copy_and_repair_deep_copy():
    ins = Instruction(description="task", requirements=["be brief"])
    repaired = ins.copy_and_repair("reason")
    # Mutating the copy's requirements should not affect the original
    repaired._requirements.append(Requirement(description="new"))
    assert len(ins._requirements) == 1


def test_copy_and_repair_format_includes_repair():
    ins = Instruction(description="task")
    repaired = ins.copy_and_repair("please fix this")
    result = repaired.format_for_llm()
    assert result.args["repair"] == "please fix this"


# --- _parse ---


def test_parse_returns_value():
    ins = Instruction(description="x")
    mot = ModelOutputThunk(value="answer")
    assert ins._parse(mot) == "answer"


def test_parse_none_returns_empty_string():
    ins = Instruction(description="x")
    mot = ModelOutputThunk(value=None)
    assert ins._parse(mot) == ""


# --- requirements property ---


def test_requirements_property():
    ins = Instruction(requirements=["be brief", "be accurate"])
    reqs = ins.requirements
    assert len(reqs) == 2
    assert all(isinstance(r, Requirement) for r in reqs)


# --- images ---


def test_init_images_stored():
    img = ImageUrlBlock("https://example.com/img.png")
    ins = Instruction(description="task", images=[img])
    assert ins._images is not None
    assert ins._images[0] is img


def test_init_images_none_by_default():
    ins = Instruction(description="task")
    assert ins._images is None


def test_format_for_llm_images_forwarded():
    img = ImageUrlBlock("https://example.com/img.png")
    ins = Instruction(description="task", images=[img])
    result = ins.format_for_llm()
    assert result.images is not None
    assert result.images[0] is img


def test_format_for_llm_images_none_by_default():
    ins = Instruction(description="task")
    result = ins.format_for_llm()
    assert result.images is None


# --- audio ---


def test_init_audio_stored():
    audio = AudioBlock(base64.b64encode(b"audio bytes").decode(), format="wav")
    ins = Instruction(description="task", audio=[audio])
    assert ins._audio is not None
    assert ins._audio[0] is audio


def test_init_audio_url_stored():
    audio_url = AudioUrlBlock("https://example.com/clip.mp3", format="mp3")
    ins = Instruction(description="task", audio=[audio_url])
    assert ins._audio is not None
    assert ins._audio[0] is audio_url


def test_init_audio_none_by_default():
    ins = Instruction(description="task")
    assert ins._audio is None


def test_format_for_llm_audio_forwarded():
    audio = AudioBlock(base64.b64encode(b"audio bytes").decode(), format="wav")
    ins = Instruction(description="task", audio=[audio])
    result = ins.format_for_llm()
    assert result.audio is not None
    assert result.audio[0] is audio


def test_format_for_llm_audio_none_by_default():
    ins = Instruction(description="task")
    result = ins.format_for_llm()
    assert result.audio is None


def test_format_for_llm_audio_and_images_together():
    audio = AudioBlock(base64.b64encode(b"audio bytes").decode(), format="wav")
    img = ImageUrlBlock("https://example.com/img.png")
    ins = Instruction(description="task", images=[img], audio=[audio])
    result = ins.format_for_llm()
    assert result.audio is not None and result.audio[0] is audio
    assert result.images is not None and result.images[0] is img


def test_copy_and_repair_preserves_audio():
    audio = AudioBlock(base64.b64encode(b"audio bytes").decode(), format="wav")
    ins = Instruction(description="task", audio=[audio])
    repaired = ins.copy_and_repair("fix this")
    assert repaired._audio is not None
    assert len(repaired._audio) == 1
    assert repaired._audio[0].value == audio.value
    assert repaired._audio[0].format == audio.format  # type: ignore[attr-defined]
    assert repaired._repair_string == "fix this"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
