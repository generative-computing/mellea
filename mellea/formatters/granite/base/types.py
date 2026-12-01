# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common Pydantic types shared across the Granite formatter package.

Defines reusable Pydantic models and mixins, including `NoDefaultsMixin` (which
suppresses unset default fields from serialized JSON output) and message/request
types for Granite model chat completions (`ChatMessage`, `ChatCompletion`,
`VLLMExtraBody`, `ChatCompletionLogProbs`, and related classes). These types are
consumed internally by the Granite intrinsic formatters.
"""

# Standard
from typing import Annotated, Any, Literal, TypeAlias

import pydantic

# Third Party
from pydantic import Field, StringConstraints


class NoDefaultsMixin:
    """Avoid filling JSON with default values.

    Mixin so that we don't need to copy and paste the code to avoid filling JSON values
    with a full catalog of the default values of rarely-used fields.
    """

    @pydantic.model_serializer(mode="wrap")
    def _workaround_for_design_flaw_in_pydantic(self, nxt):
        """Workaround for Pydantic serialization design flaw.

        Workaround for a design flaw in Pydantic that forces users to accept
        unnecessary garbage in their serialized JSON data or to override
        poorly-documented serialization hooks repeatedly.  Automates overriding said
        poorly-documented serialization hooks for a single dataclass.

        See https://github.com/pydantic/pydantic/issues/4554 for the relevant dismissive
        comment from the devs. This comment suggests overriding :func:`dict()`, but that
        method was disabled a year later. Now you need to add a custom serializer method
        with a `@model_serializer` decorator.

        See the docs at
        https://docs.pydantic.dev/latest/api/functional_serializers/
        for some dubious information on how this API works.
        See comments below for important gotchas that aren't in the documentation.
        """
        # Start with the value that self.model_dump() would return without this mixin.
        # Otherwise serialization of sub-records will be inconsistent.
        serialized_value = nxt(self)

        # Figure out which fields are set. Pydantic does not make this easy.
        # Start with fields that are set in __init__() or in the JSON parser.
        fields_to_retain_set = self.model_fields_set

        # Add in fields that were set during validation and extra fields added by
        # setattr().  These fields all go to self.model.extra
        if self.model_extra is not None:  # model_extra is sometimes None. Not sure why.
            # model_extra is a dictionary. There is no self.model_extra_fields_set.
            fields_to_retain_set |= set(self.model_extra)

        # Use a subclass hook for the additional fields that fall through the cracks.
        fields_to_retain_set |= set(self._keep_these_fields())

        # Avoid changing Pydantic's field order or downstream code that computes a
        # diff over JSON strings will break.
        fields_to_retain = [k for k in serialized_value if k in fields_to_retain_set]

        # Fields that weren't in the original serialized value should be in a consistent
        # order to ensure consistent serialized output.
        # Use alphabetical order for now and hope for the best.
        fields_to_retain.extend(sorted(fields_to_retain_set - self.model_fields_set))

        result = {}
        for f in fields_to_retain:
            if f in serialized_value:
                result[f] = serialized_value[f]
            else:
                # Sometimes Pydantic adds fields to self.model_fields_set without adding
                # them to the output of self.model_dump()
                result[f] = getattr(self, f)
        for f in self._reserialize_these_fields():
            # Sometimes Pydantic's serializer fails to serialize sub-objects correctly
            field_value = getattr(self, f)
            if field_value is not None:
                result[f] = field_value.model_dump()
        return result

    def _keep_these_fields(self) -> tuple[str, ...]:
        """Add specific default values to serialized JSON.

        Dataclasses that include this mixin can override this method to add specific
        default values to serialized JSON.

        This is necessary for round-tripping to JSON when there are fields that
        determine which dataclass to use for deserialization.
        """
        return ()

    def _reserialize_these_fields(self) -> tuple[str, ...]:
        """Replace serialized field values.

        Dataclasses that include this mixin can override this method to trigger
        replacing the serialized values of fields with the results of calling
        :func:`model_dump()` on this fields.

        This is necessary because Pydantic's serializer sometimes produces incorrect
        outputs for child objects for reasons unknown when called on the parent object.
        """
        return ()


class _ChatMessageBase(pydantic.BaseModel, NoDefaultsMixin):
    """Base class for all message types.

    Due to the vagaries of Pydantic's JSON parser, we use this class only for common
    functionality, and NOT for defining a common dataclass base type. Use the
    :class:`ChatMessage` type alias to annotate a field or argument as accepting all
    subclasses of this one.
    """

    content: str
    """The message's text content. Only `AssistantMessage` may have none (a
    turn that only calls tools)."""

    def _keep_these_fields(self):
        return ("role",)


class UserMessage(_ChatMessageBase):
    """User message for an IBM Granite model chat completion request.

    Attributes:
        role (str): Always `"user"`, identifying the message sender.
    """

    role: Literal["user"] = "user"


class DocumentMessage(_ChatMessageBase):
    """Document message for Granite model chat completion.

    Document message for an IBM Granite model (from the Ollama library) chat
    completion request.

    Attributes:
        role (str): A string matching the pattern `"document <name>"`,
            identifying this message as a document fragment.
    """

    role: Annotated[str, StringConstraints(pattern=r"^document .+$")]


class ToolCallFunction(pydantic.BaseModel, NoDefaultsMixin):
    """The function a tool call invokes: its name and arguments.

    Part of the OpenAI tool-call format, nested inside `ToolCall`.

    Attributes:
        name (str): The name of the tool to invoke.
        arguments (str | dict[str, Any] | None): The arguments, as a JSON
            string (OpenAI wire format) or a parsed dict. Conforms to the
            parameter schema of the associated tool definition.
    """

    name: str
    arguments: str | dict[str, Any] | None = None


class ToolCall(pydantic.BaseModel, NoDefaultsMixin):
    """A single tool-call entry in the OpenAI format.

    This is the format every OpenAI-compatible backend produces, and the one
    the Granite 4.0 and 4.1 chat templates render. Granite 3.x chat templates
    cannot render conversations with tool calls in this format.

    Attributes:
        id (str | None): An optional unique identifier for this tool call,
            used to correlate calls with their results.
        type (str): Always `"function"`.
        function (ToolCallFunction): The function name and arguments.
    """

    id: str | None = None
    type: Literal["function"] = "function"
    function: ToolCallFunction


class AssistantMessage(_ChatMessageBase):
    """Assistant message for chat completion.

    Lowest-common-denominator assistant message for an IBM Granite model chat
    completion request.

    Attributes:
        role (str): Always `"assistant"`, identifying the message sender.
        content (str | None): The message's text content; `None` on a turn
            that only calls tools (the OpenAI format). In a request, an
            assistant turn has content, tool calls, or both
            (`ChatCompletion` checks it).
        tool_calls (list[ToolCall] | None): Optional list of tool calls
            requested by the assistant during this turn.
        reasoning_content (str | None): Optional chain-of-thought or reasoning
            text produced by the model before the final response.
    """

    role: Literal["assistant"] = "assistant"
    content: str | None = None  # type: ignore[assignment]
    tool_calls: list[ToolCall] | None = None
    reasoning_content: str | None = None


class ToolResultMessage(_ChatMessageBase):
    """Tool result message from chat completion.

    Message containing the result of a tool call in an IBM Granite model chat completion
    request.

    Attributes:
        role (str): Always `"tool"`, identifying this as a tool-result message.
        tool_call_id (str | None): The identifier of the tool call this message
            responds to, when the backend that made the call gave it one
            (OpenAI-compatible backends do; Hugging Face and Ollama usually
            do not), as `ToolCall.id` is optional.
    """

    role: Literal["tool"] = "tool"
    tool_call_id: str | None = None


class SystemMessage(_ChatMessageBase):
    """System message for an IBM Granite model chat completion request.

    Attributes:
        role (str): Always `"system"`, identifying this as a system-level instruction.
    """

    role: Literal["system"] = "system"


class DeveloperMessage(_ChatMessageBase):
    """Developer system message for a chat completion request.

    Attributes:
        role (str): Always `"developer"`, identifying this as a developer-role message.
    """

    role: Literal["developer"] = "developer"


ChatMessage: TypeAlias = (
    UserMessage
    | AssistantMessage
    | ToolResultMessage
    | SystemMessage
    | DeveloperMessage
    | DocumentMessage
)
"""Type alias for all message types. We use this Union instead of the actual base class
:class:`_ChatMessageBase` so that Pydantic can parse the message list from JSON."""


class ToolDefinition(pydantic.BaseModel, NoDefaultsMixin):
    """An entry in the `tools` list in an IBM Granite model chat completion request.

    Attributes:
        name (str): The name used to identify and invoke the tool.
        description (str | None): An optional human-readable description of
            what the tool does.
        parameters (dict[str, Any] | None): An optional JSON Schema object
            describing the tool's input parameters.
    """

    name: str
    description: str | None = None

    # This field holds a JSON schema for a record, but the `jsonschema` package doesn't
    # define an object type for such a schema, instead using a dictionary.
    parameters: dict[str, Any] | None = None


class Document(pydantic.BaseModel, NoDefaultsMixin):
    """RAG document for retrieval.

    RAG documents, which in practice are usually snippets drawn from larger
    documents.

    Attributes:
        text (str): The textual content of the document snippet.
        title (str | None): An optional title for the document.
        doc_id (str | None): An optional string identifier for the document,
            required by some backends such as vLLM.
    """

    text: str
    title: str | None = None

    # vLLM requires document IDs to be strings
    doc_id: str | None = None


class ChatTemplateKwargs(pydantic.BaseModel):
    """Keyword arguments for chat template.

    Values that can appear in the `chat_template_kwargs` portion of a valid chat
    completion request for a Granite model.

    Attributes:
        model_config (ConfigDict): Pydantic model configuration allowing
            arbitrary types and extra fields to be passed through to
            model-specific I/O processors.
    """

    model_config = pydantic.ConfigDict(
        # Pass through arbitrary additional keyword arguments for handling by
        # model-specific I/O processors.
        arbitrary_types_allowed=True,
        extra="allow",
    )


class VLLMExtraBody(pydantic.BaseModel, NoDefaultsMixin):
    """Extra body parameters for vLLM API.

    Elements of `vllm.entrypoints.openai.protocol.ChatCompletionRequest` that
    are not part of OpenAI's protocol and need to be stuffed into the
    "extra_body" parameter of a chat completion request.

    Attributes:
        documents (list[Document] | None): RAG documents made accessible to
            the model during generation, if the template supports RAG.
        add_generation_prompt (bool): When `True`, the generation prompt is
            appended to the rendered chat template. Defaults to `True`.
        chat_template_kwargs (ChatTemplateKwargs | None): Additional keyword
            arguments forwarded to the chat template renderer.
        structured_outputs (dict | None): Optional JSON schema that constrains
            the model's output format.
    """

    documents: list[Document] | None = Field(
        default=None,
        description=(
            "A list of dicts representing documents that will be accessible to "
            "the model if it is performing RAG (retrieval-augmented generation)."
            " If the template does not support RAG, this argument will have no "
            "effect. We recommend that each document should be a dict containing "
            '"title" and "text" keys.'
        ),
    )
    add_generation_prompt: bool = Field(
        default=True,
        description=(
            "If true, the generation prompt will be added to the chat template. "
            "This is a parameter used by chat template in tokenizer config of the "
            "model."
        ),
    )
    chat_template_kwargs: ChatTemplateKwargs | None = pydantic.Field(
        default=None,
        description=(
            "Additional kwargs to pass to the template renderer. "
            "Will be accessible by the chat template. "
            "Restricted to fields that at least one Granite model "
            "supports."
        ),
    )
    structured_outputs: dict | None = Field(
        default=None,
        description=("If specified, the output will follow the specified schema."),
    )

    model_config = pydantic.ConfigDict(
        # If an input to this library is an actual vLLM chat completion request, then
        # the request will likely contain additional fields. Pass these fields through
        # to input processing routines in `mellea.formatters.granite`.
        extra="allow"
    )

    def _reserialize_these_fields(self):
        """Hook for reserializing fields.

        We need to set this because subclasses override chat_template_kwargs with a
        class-specific type.
        """
        return ("chat_template_kwargs",)


class ChatCompletion(pydantic.BaseModel, NoDefaultsMixin):
    """Chat completion request schema.

    Subset of the schema of a chat completion request in vLLM's OpenAI-compatible
    inference API that is exercised by Granite models.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionRequest` for
    more information.

    Attributes:
        messages (list[ChatMessage]): The ordered list of chat messages forming
            the conversation history.
        model (str | None): An optional model identifier specifying which model
            to use for the completion.
        tools (list[ToolDefinition] | None): An optional list of tool
            definitions made available to the model during generation.
        extra_body (VLLMExtraBody | None): Optional vLLM-specific parameters
            not covered by the OpenAI protocol, such as documents and
            chat-template kwargs.
    """

    messages: list[ChatMessage]
    model: str | None = None
    tools: list[ToolDefinition] | None = None
    extra_body: VLLMExtraBody | None = Field(
        default=None, description=("Additional VLLM-specific arguments go here.")
    )

    @pydantic.model_validator(mode="after")
    def _validate_assistant_turns(self):
        """Validate that every assistant turn has content or tool calls.

        Only a request is checked: a model's response may come back with no
        content (a server that strips tokens from it; see the result
        processor's `logprobs_workaround`).

        Raises:
            ValueError: If an assistant message has neither content nor tool calls.
        """
        for i, message in enumerate(self.messages):
            if (
                isinstance(message, AssistantMessage)
                and message.content is None
                and not message.tool_calls
            ):
                raise ValueError(
                    f"Assistant message {i} has neither content nor tool calls."
                )
        return self

    def _documents(self) -> list[Document] | None:
        """Fetch documents attached to chat completion.

        Convenience method for internal code to fetch documents attached to the
        chat completion without having to dig into `extra_body`.
        """
        if self.extra_body:
            return self.extra_body.documents
        return None

    def _chat_template_kwargs(self) -> ChatTemplateKwargs | None:
        """Fetch chat template arguments.

        Convenience method for internal code to fetch chat template arguments
        without having to dig into `extra_body`.
        """
        if self.extra_body:
            return self.extra_body.chat_template_kwargs
        return None

    model_config = pydantic.ConfigDict(
        # If an input to this library is an actual vLLM chat completion request, then
        # the request will likely contain additional fields. Pass these fields through
        # to input processing routines in `mellea.formatters.granite`.
        extra="allow"
    )


class GraniteChatCompletion(ChatCompletion):
    """Granite chat completion request.

    Lowest-common-denominator inputs to a chat completion request for an IBM Granite
    model.
    """

    @pydantic.model_validator(mode="after")
    def _validate_vllm_stuff_in_extra_body(self):
        """Validate non-standard VLLM fields.

        Non-standard VLLM fields should be passed via the `extra_body` parameter.
        Make sure the user didn't stuff them into the root, which is currently set up
        to allow arbitrary additional fields.
        """
        model_fields = list(VLLMExtraBody.model_fields.keys())
        for attr_name in model_fields:
            if hasattr(self, attr_name):
                raise ValueError(
                    f"Attempted to pass '{attr_name}' parameter at top "
                    f"level of the chat completion request. "
                    f"Please place this parameter at extra_body."
                    f"{attr_name} for compatibility with the OpenAI "
                    f"Python API."
                )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_documents_at_top_level(self):
        """Validate documents at top level.

        Documents for a Granite model chat completion request should be passed in the
        `documents` argument at the top level of the `extra_body` portion of the
        request.

        Detect cases where the documents are hanging off of `chat_template_kwargs`
        and sanitize appropriately.
        """
        if self is None:
            # Weird Pydantic corner case
            return self

        if (
            self.extra_body
            and self.extra_body.chat_template_kwargs
            and hasattr(self.extra_body.chat_template_kwargs, "documents")
        ):
            if self.extra_body.documents is not None:
                raise ValueError(
                    "Conflicting values of documents found in top-level "
                    "'documents' parameter and inside "
                    "'chat_template_kwargs'"
                )
            if not isinstance(self.extra_body.chat_template_kwargs.documents, list):
                raise ValueError(
                    "'documents' parameter inside 'chat_template_kwargs' is not a list"
                )

            # Round-trip through dict so that documents field disappears from JSON
            # representation.
            args = self.extra_body.chat_template_kwargs.model_dump()
            self.documents = [Document.model_validate(d) for d in args["documents"]]
            del args["documents"]
            self.extra_body.chat_template_kwargs = ChatTemplateKwargs.model_validate(
                args
            )

        return self


class Logprob(pydantic.BaseModel, NoDefaultsMixin):
    """Prompt log-probability from vLLM API.

    Subset of the vLLM API passing **prompt** log-probabilities back from vLLM's
    OpenAI-compatible server.

    Note that this is different from the API for token logprobs.

    See the class `vllm.entrypoints.openai.protocol.Logprob` for
    more information.

    Attributes:
        logprob (float): The log-probability value for this token.
        rank (int | None): The rank of this token among the top candidates,
            if available.
        decoded_token (str | None): The decoded string representation of the
            token, if available.
    """

    logprob: float
    rank: int | None = None
    decoded_token: str | None = None


class ChatCompletionLogProb(pydantic.BaseModel, NoDefaultsMixin):
    """Token log-probability from vLLM API.

    Subset of the vLLM API passing **token** log-probabilities back from vLLM's
    OpenAI-compatible server.

    Note that this is different from the API for prompt logprobs.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionLogProb` for
    more information.

    Attributes:
        token (str): The decoded token string.
        logprob (float): The log-probability of the token. Defaults to
            `-9999.0` when not returned by the server.
        bytes (list[int] | None): The UTF-8 byte values of the token,
            if provided by the server.
    """

    token: str
    logprob: float = -9999.0
    bytes: list[int] | None = None


class ChatCompletionLogProbsContent(ChatCompletionLogProb):
    """Token log-probabilities content from vLLM API.

    Subset of the vLLM API passing token log-probabilities back from vLLM's
    OpenAI-compatible server.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionLogProbsContent` for
    more information.

    Attributes:
        top_logprobs (list[ChatCompletionLogProb]): The list of top-k
            candidate tokens and their log-probabilities at this position.
    """

    top_logprobs: list[ChatCompletionLogProb] = Field(default_factory=list)


class ChatCompletionLogProbs(pydantic.BaseModel, NoDefaultsMixin):
    """Token logprobs for chat completion choice.

    Subset of the schema of a token logprobs for a single choice in a chat completion
    result in vLLM's OpenAI-compatible inference API.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionLogProbs` for
    more information.

    Attributes:
        content (list[ChatCompletionLogProbsContent] | None): Per-token
            log-probability entries for each generated token, or `None` if
            logprobs were not requested.
    """

    content: list[ChatCompletionLogProbsContent] | None = None


class ChatCompletionResponseChoice(pydantic.BaseModel, NoDefaultsMixin):
    """Single choice in chat completion result from vLLM API.

    Subset of the schema of a single choice in a chat completion result in vLLM's
    OpenAI-compatible inference API that is exercised by Granite intrinsics.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionResponseChoice` for
    more information.

    Attributes:
        index (int): The zero-based index of this choice in the response.
        message (ChatMessage): The generated message for this choice.
        logprobs (ChatCompletionLogProbs | None): Token log-probabilities for
            this choice, if they were requested.
        finish_reason (str | None): The reason the model stopped generating.
            Defaults to `"stop"` per the OpenAI specification.
    """

    index: int
    message: ChatMessage
    logprobs: ChatCompletionLogProbs | None = None
    # per OpenAI spec this is the default
    finish_reason: str | None = "stop"


class ChatCompletionResponse(pydantic.BaseModel, NoDefaultsMixin):
    """Chat completion result from vLLM API.

    Subset of the schema of a chat completion result in vLLM's OpenAI-compatible
    inference API that is exercised by Granite intrinsics.

    See the class `vllm.entrypoints.openai.protocol.ChatCompletionResponse` for
    more information.

    Attributes:
        choices (list[ChatCompletionResponseChoice]): The list of generated
            response choices returned by the model.
        prompt_logprobs (list[dict[int, Logprob] | None] | None): Per-token
            prompt log-probabilities returned by vLLM, if requested. This
            field is not part of the OpenAI specification.
        model_config (ConfigDict): Pydantic configuration allowing extra fields
            to be passed through when transforming data.
    """

    choices: list[ChatCompletionResponseChoice]

    # vLLM-specific fields that are not in OpenAI spec
    prompt_logprobs: list[dict[int, Logprob] | None] | None = None

    model_config = pydantic.ConfigDict(
        # Actual response objects will contain additional fields which this library
        # ignores, but we need to pass them through when transforming data.
        extra="allow"
    )
