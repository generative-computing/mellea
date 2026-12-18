# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A method to generate outputs based on python functions and a Generative Stub function."""

import abc
import functools
import inspect
import json
import types
import warnings
from collections.abc import Awaitable, Callable, Coroutine
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Generic,
    Literal,
    ParamSpec,
    Self,
    TypedDict,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

import pydantic_core
from pydantic import BaseModel, Field, create_model

import mellea.stdlib.functional as mfuncs

from ...core import (
    Backend,
    CBlock,
    Component,
    Context,
    MelleaLogger,
    ModelOutputThunk,
    Requirement,
    SamplingResult,
    SamplingStrategy,
    Span,
    TemplateRepresentation,
    ValidationResult,
)
from ...helpers.annotation_helpers import resolve_signature_annotations
from ..context import SimpleContext
from ..requirements.requirement import reqify
from ..session import MelleaSession

P = ParamSpec("P")
R = TypeVar("R")


class FunctionResponse(BaseModel, Generic[R]):
    """Generic base class for function response formats.

    Attributes:
        result (R): The value returned by the generative function.
    """

    result: R = Field(description="The function result")


def create_response_format(func: Callable[..., R]) -> type[FunctionResponse[R]]:
    """Create a Pydantic response format class for a given function.

    Args:
        func: A function with exactly one argument

    Returns:
        A Pydantic model class that inherits from FunctionResponse[T]
    """
    # `get_type_hints` resolves every annotation, including ones this function
    # never reads, so a parameter or return type that only exists under
    # `if TYPE_CHECKING:` raises `NameError` here — at decoration time, so the
    # module cannot even be imported. Only the return type is read below, and an
    # unannotated function already falls back to `Any`; degrade an unresolvable
    # one to the same `Any` rather than failing the decoration outright.
    try:
        return_type = get_type_hints(func).get("return", Any)
    except Exception as e:
        MelleaLogger.get_logger().debug(
            "Could not resolve type hints for '%s' (%s); "
            "falling back to `Any` for the response model: %s",
            getattr(func, "__name__", func),
            type(e).__name__,
            e,
        )
        return_type = Any

    class_name = f"{func.__name__.replace('_', ' ').title().replace(' ', '')}Response"

    ResponseModel = create_model(
        class_name,
        result=(return_type, Field(description=f"Result of {func.__name__}")),
        __base__=FunctionResponse[return_type],  # type: ignore
    )

    return ResponseModel


class FunctionDict(TypedDict):
    """Return Type for a Function Component.

    Attributes:
        name (str): The function's `__name__`.
        signature (str): The function's parameter signature as a string. Not used
            by the default `GenerativeStub.jinja2`; kept for custom templates.
        docstring (str | None): The function's docstring, or `None` if absent.
        return_type (str): The function's return annotation as a string, or
            `Any` if it has none.
    """

    name: str
    signature: str
    docstring: str | None
    return_type: str


class ArgumentDict(TypedDict):
    """Return Type for an Argument Component.

    Attributes:
        name (str | None): The parameter name.
        annotation (str | None): The parameter's type annotation as a string.
        value (str | None): The bound value for this parameter as a string.
    """

    name: str | None
    annotation: str | None
    value: str | None


class Argument:
    """A single function argument with its name, type annotation, and value.

    Args:
        annotation (str | None): The parameter's type annotation as a string.
        name (str | None): The parameter name.
        value (str | None): The bound value for this parameter as a string.
    """

    def __init__(
        self,
        annotation: str | None = None,
        name: str | None = None,
        value: str | None = None,
    ):
        """Initialize Argument with optional name, type annotation, and bound value."""
        self._argument_dict: ArgumentDict = {
            "name": name,
            "annotation": annotation,
            "value": value,
        }


class Arguments(CBlock):
    """A `CBlock` that renders a list of `Argument` objects as human-readable text.

    Each argument is formatted as `"- name: value  (type: annotation)"` and the
    items are newline-joined into a single string suitable for inclusion in a prompt.

    Args:
        arguments (list[Argument]): The list of bound function arguments to render.
    """

    def __init__(self, arguments: list[Argument]):
        """Initialize Arguments by rendering a list of Argument objects as a formatted string."""
        # Make meta the original list of arguments and create a list of textual representations.
        meta: dict[str, Any] = {}
        text_args = []
        for arg in arguments:
            assert arg._argument_dict["name"] is not None
            meta[arg._argument_dict["name"]] = arg
            text_args.append(
                f"- {arg._argument_dict['name']}: {arg._argument_dict['value']}  (type: {arg._argument_dict['annotation']})"
            )

        super().__init__("\n".join(text_args), meta)


class ArgPreconditionRequirement(Requirement):
    """Specific requirement with template for validating precondition requirements against a set of args.

    Args:
        req (Requirement): The underlying requirement to wrap. All method calls
            are delegated to this requirement.

    """

    def __init__(self, req: Requirement):
        """Initialize ArgPreconditionRequirement by wrapping an existing Requirement."""
        self.req = req

    def __getattr__(self, name):
        return getattr(self.req, name)

    def __copy__(self):
        return ArgPreconditionRequirement(req=self.req)

    def __deepcopy__(self, memo):
        return ArgPreconditionRequirement(deepcopy(self.req, memo))


class RequirementsNotMetWarning(UserWarning):
    """Warning emitted when a generative stub's sampling strategy runs out of attempts without satisfying the requirements.

    The stub still returns the best of the failed attempts, so the returned value may not meet `requirements`.
    """


class PreconditionException(Exception):
    """Exception raised when validation fails for a generative stub's arguments.

    Args:
        message (str): Human-readable description of the failure.
        validation_results (list[ValidationResult]): The individual validation
            results from the failed precondition checks.

    Attributes:
        validation (list[ValidationResult]): The validation results from the
            failed precondition checks.
    """

    def __init__(
        self, message: str, validation_results: list[ValidationResult]
    ) -> None:
        """Initialize PreconditionException with a message and the list of failed validation results."""
        super().__init__(message)
        self.validation = validation_results


class Function(Generic[P, R]):
    """Wraps a callable with its introspected `FunctionDict` metadata.

    Stores the original callable alongside its name, signature, and docstring
    as produced by `describe_function`, so generative stubs can render them
    into prompts without re-inspecting the function each time.

    Args:
        func (Callable): The callable to wrap and introspect.
    """

    def __init__(self, func: Callable[P, R]):
        """Initialize Function by wrapping a callable and capturing its metadata."""
        self._func: Callable[P, R] = func
        self._function_dict: FunctionDict = describe_function(func)


def _format_type(annotation: Any) -> str:
    """Render a type annotation for a prompt, without module paths.

    `inspect.formatannotation` drops the `builtins.` prefix but keeps every other
    module path (`tasks.Person`, `__main__.Person`), and `str(type)` renders a class
    as `<class 'str'>`. Neither path carries meaning for the model, so this
    renders every type by its bare `__name__` — which also drops the
    `main.<locals>.` prefix of a class defined inside a function, and the outer
    class of a nested one. A postponed annotation that could
    not be resolved is a string, and renders bare (`Decimal`, not `'Decimal'`) so
    it is not mistaken for a string-typed value.
    """
    if annotation is inspect.Parameter.empty or annotation is Any:
        return "Any"
    if annotation is None or annotation is type(None):
        return "None"
    if annotation is Ellipsis:  # The `...` in `tuple[int, ...]`.
        return "..."
    if isinstance(annotation, str):
        return annotation
    if isinstance(annotation, ForwardRef):
        return annotation.__forward_arg__
    if isinstance(annotation, TypeVar):
        return annotation.__name__
    if isinstance(annotation, list):  # The parameter list of a `Callable[[...], R]`.
        return "[" + ", ".join(_format_type(a) for a in annotation) + "]"

    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return f"Literal[{', '.join(repr(a) for a in args)}]"
    if origin is Annotated:
        return _format_type(args[0])
    if origin is Union or origin is types.UnionType:
        return " | ".join(_format_type(a) for a in args)
    if origin is not None and args:
        name = getattr(origin, "__name__", None) or _format_type(origin)
        return f"{name}[{', '.join(_format_type(a) for a in args)}]"
    if isinstance(annotation, type):
        return annotation.__name__
    return inspect.formatannotation(annotation)


def _format_signature(sig: inspect.Signature) -> str:
    """Render a signature for a prompt, with every annotation via `_format_type`."""
    params = []
    for p in sig.parameters.values():
        text = p.name
        if p.annotation is not inspect.Parameter.empty:
            text += f": {_format_type(p.annotation)}"
        if p.default is not inspect.Parameter.empty:
            text += f" = {p.default!r}"
        params.append(text)
    signature = f"({', '.join(params)})"
    if sig.return_annotation is not inspect.Signature.empty:
        signature += f" -> {_format_type(sig.return_annotation)}"
    return signature


def _format_value(val: Any) -> str:
    """Render an argument value for a prompt as JSON.

    Pydantic models, dataclasses, dicts and lists render as JSON, which is what the
    model also emits for structured output; `str()` would show a Pydantic model as
    `field='value' other=[Thought(...)]`. Strings are JSON-encoded too, so an
    embedded quote or newline is escaped rather than ending the quoted value early
    or breaking the `- name: value` line.
    """
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    try:
        return json.dumps(pydantic_core.to_jsonable_python(val), ensure_ascii=False)
    except Exception:
        return str(val)


def _json_shape(schema: dict[str, Any], defs: dict[str, Any]) -> str:
    """Render a JSON schema as a compact, readable shape for a prompt.

    For example `{"owner": string, "task": string}` rather than the raw schema.
    The raw schema's `$defs` / `$ref` indirection measurably confuses some models
    (one answered `[]` for nearly every `list[Model]` return), and structured
    output already enforces the exact schema, so the prompt only needs the shape.
    A model referenced from inside itself renders by name to stop the recursion.
    """
    return _json_shape_inner(schema, defs, frozenset())


def _json_shape_inner(
    schema: dict[str, Any], defs: dict[str, Any], seen: frozenset[str]
) -> str:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        if name in seen or name not in defs:
            return name
        return _json_shape_inner(defs[name], defs, seen | {name})
    if "enum" in schema:
        return " | ".join(json.dumps(v) for v in schema["enum"])
    if "const" in schema:
        return json.dumps(schema["const"])
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            return " | ".join(_json_shape_inner(s, defs, seen) for s in schema[key])
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(
            _json_shape_inner({**schema, "type": k}, defs, seen) for k in kind
        )
    if kind == "object":
        props = schema.get("properties")
        if props:
            fields_ = ", ".join(
                f"{json.dumps(k)}: {_json_shape_inner(v, defs, seen)}"
                for k, v in props.items()
            )
            return "{" + fields_ + "}"
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and extra:
            return "{string: " + _json_shape_inner(extra, defs, seen) + ", ...}"
        return "object"
    if kind == "array":
        # A fixed-length tuple (`tuple[int, str]`) lists one schema per position.
        prefix = schema.get("prefixItems")
        if isinstance(prefix, list) and prefix:
            return (
                "[" + ", ".join(_json_shape_inner(p, defs, seen) for p in prefix) + "]"
            )
        if schema.get("maxItems") == 0:  # `tuple[()]`
            return "[]"
        items = schema.get("items")
        if isinstance(items, dict) and items:
            return "[" + _json_shape_inner(items, defs, seen) + ", ...]"
        return "[...]"
    if kind in ("string", "integer", "number", "boolean", "null"):
        return kind
    return "any"


def _result_shape(response_model: type[BaseModel]) -> str:
    """Return the compact JSON shape of `response_model`'s `result` field.

    A return type with no JSON schema (e.g. `-> Callable[[int], int]`) makes
    `model_json_schema()` raise. That runs at decoration time, so degrade to the
    `any` shape with a debug log, as `create_response_format` does for an
    unresolvable return type, rather than failing the module's import. Such a stub
    still fails when called, where structured output needs the schema.
    """
    try:
        schema = response_model.model_json_schema()
    except Exception as e:
        MelleaLogger.get_logger().debug(
            "Could not build a JSON schema for '%s' (%s); "
            "falling back to the `any` result shape in the prompt: %s",
            response_model.__name__,
            type(e).__name__,
            e,
        )
        return "any"
    return _json_shape(schema["properties"]["result"], schema.get("$defs", {}))


def describe_function(func: Callable) -> FunctionDict:
    """Generates a FunctionDict given a function.

    Args:
        func : Callable function that needs to be passed to generative stub.

    Returns:
        FunctionDict: Function dict of the passed function.
    """
    # This signature is rendered directly into the prompt by
    # `GenerativeStub.jinja2`, so unlike the other call sites the return
    # annotation *is* consumed by the model. An unresolvable one (a
    # `TYPE_CHECKING`-only import, or a forward reference) is left as its
    # postponed string, and `_format_signature` renders it bare — `-> Decimal` —
    # because `str(inspect.Signature)` would quote it as `-> 'Decimal'`, which a
    # small model can read as "returns a string".
    sig = resolve_signature_annotations(func)
    return {
        "name": func.__name__,
        "signature": _format_signature(sig),
        "docstring": inspect.getdoc(func),
        "return_type": _format_type(sig.return_annotation),
    }


def get_argument(func: Callable, key: str, val: Any) -> Argument:
    """Returns an argument given a parameter.

    Note: Formats the value for the prompt: strings are quoted, and structured
    values (Pydantic models, dataclasses, dicts, lists) are rendered as JSON.

    Args:
        func : Callable Function
        key : Arg key
        val : Arg value

    Returns:
        Argument: an argument object representing the given parameter.
    """
    # Resolve postponed annotations (PEP 563). Only the named parameter's
    # annotation is read below, so an unresolvable return type must not fail the
    # call — see `resolve_signature_annotations`.
    sig = resolve_signature_annotations(func)
    param = sig.parameters.get(key)
    if param and param.annotation is not inspect.Parameter.empty:
        param_type = param.annotation
    else:
        param_type = type(val)

    if param_type is str:
        val = str(val)

    return Argument(_format_type(param_type), key, _format_value(val))


def bind_function_arguments(
    func: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> dict[str, Any]:
    """Bind arguments to function parameters and return as dictionary.

    Args:
        func: The function to bind arguments for.
        *args: Positional arguments to bind.
        **kwargs: Keyword arguments to bind.

    Returns:
        Dictionary mapping parameter names to bound values with defaults applied.

    Raises:
        TypeError: If required parameters from the original function are missing
            from the provided arguments.
    """
    signature = inspect.signature(func)
    try:
        bound_arguments = signature.bind(*args, **kwargs)
    except TypeError as e:
        # Provide a clear error message when parameters from the original function are missing
        if "missing" in str(e) and "required" in str(e):
            raise TypeError(
                f"generative stub is missing required parameter(s) from the original function '{func.__name__}': {e}"
            ) from e

        # Else re-raise the error if it's not the expected error.
        raise e
    bound_arguments.apply_defaults()
    return dict(bound_arguments.arguments)


@dataclass
class ExtractedArgs:
    """Used to extract the mellea args and original function args. See @generative decorator for additional notes on these fields.

    These args must match those allowed by any overload of GenerativeStub.__call__.

    Attributes:
        f_args (tuple[Any, ...]): Positional args from the original function call;
            used to detect incorrectly passed args to generative stubs.
        f_kwargs (dict[str, Any]): Keyword args intended for the original function.
        m (MelleaSession | None): The active Mellea session, if provided.
    """

    f_args: tuple[Any, ...]
    """*args from the original function, used to detect incorrectly passed args to generative stubs"""

    f_kwargs: dict[str, Any]
    """**kwargs from the original function"""

    m: MelleaSession | None = None
    context: Context | None = None
    backend: Backend | None = None
    model_options: dict | None = None
    strategy: SamplingStrategy | None = None

    precondition_requirements: list[Requirement | str] | None = None
    """requirements used to check the input"""

    requirements: list[Requirement | str] | None = None
    """requirements used to check the output"""

    def __init__(self):
        """Used to extract the mellea args and original function args."""
        self.f_args = tuple()
        self.f_kwargs = {}


_disallowed_param_names = [field.name for field in fields(ExtractedArgs())]
"""A list of parameter names used by Mellea. Cannot use these in functions decorated with @generative."""


class GenerativeStub(Component[R], Generic[P, R]):
    """Abstract base class for AI-powered function wrappers produced by `@generative`.

    A `GenerativeStub` wraps a callable and uses an LLM to generate its output.
    Subclasses (`SyncGenerativeStub`, `AsyncGenerativeStub`) implement
    `__call__` for synchronous and asynchronous invocation respectively.
    The function's name, docstring, bound arguments, and return type are rendered
    into a prompt that asks the LLM to perform the task and reply with JSON of the
    return type's shape.

    Args:
        func (Callable): The function whose behaviour the LLM should perform.

    Attributes:
        precondition_requirements (list[Requirement]): Requirements validated
            against the function's input arguments before generation.
        requirements (list[Requirement]): Requirements validated against the
            LLM's generated output.
    """

    def __init__(self, func: Callable[P, R]):
        """Initialize GenerativeStub by wrapping the given callable and validating its parameter names.

        Raises:
            ValueError: if the decorated function has a parameter name used by generative stubs
        """
        sig = inspect.signature(func)
        problematic_param_names: list[str] = []
        for param in sig.parameters.keys():
            if param in _disallowed_param_names:
                problematic_param_names.append(param)

        if len(problematic_param_names):
            raise ValueError(
                f"cannot create a generative stub with disallowed parameter names: {problematic_param_names}"
            )

        self._function = Function(func)
        self._arguments: Arguments | None = None
        functools.update_wrapper(self, func)

        self._response_model = create_response_format(self._function._func)
        self._repair_string: str | None = None
        self._result_shape: str = _result_shape(self._response_model)

        # Set when calling the decorated func.
        self.precondition_requirements: list[Requirement] = []
        self.requirements: list[Requirement] = []

    @abc.abstractmethod
    def __call__(self, *args, **kwargs) -> tuple[R, Context] | R:
        """Call the generative stub. See subclasses for more information."""
        ...

    @staticmethod
    def extract_args_and_kwargs(*args, **kwargs) -> ExtractedArgs:
        """Take a mix of args and kwargs for both the generative stub and the original function and extract them. Ensures the original function's args are all kwargs.

        Args:
            args: Positional arguments; the first must be either a
                `MelleaSession` or a `Context` instance.
            kwargs: Keyword arguments for both the generative stub machinery
                (e.g. `m`, `context`, `backend`, `requirements`) and the
                wrapped function's own parameters.

        Returns:
            ExtractedArgs: A dataclass of the required args for mellea and the
            original function. Either session or (backend, context) will be
            non-None.

        Raises:
            TypeError: If any of the original function's parameters were passed
                as positional args or if required mellea parameters are missing.
        """

        def _session_extract_args_and_kwargs(
            m: MelleaSession,
            precondition_requirements: list[Requirement | str] | None = None,
            requirements: list[Requirement | str] | None = None,
            strategy: SamplingStrategy | None = None,
            model_options: dict | None = None,
            *args,
            **kwargs,
        ):
            """Helper function for extracting args. Used when a session is passed."""
            extracted = ExtractedArgs()
            extracted.m = m
            extracted.precondition_requirements = precondition_requirements
            extracted.requirements = requirements
            extracted.strategy = strategy
            extracted.model_options = model_options
            extracted.f_args = args
            extracted.f_kwargs = kwargs
            return extracted

        def _context_backend_extract_args_and_kwargs(
            context: Context,
            backend: Backend,
            precondition_requirements: list[Requirement | str] | None = None,
            requirements: list[Requirement | str] | None = None,
            strategy: SamplingStrategy | None = None,
            model_options: dict | None = None,
            *args,
            **kwargs,
        ):
            """Helper function for extracting args. Used when a context and a backend are passed."""
            extracted = ExtractedArgs()
            extracted.context = context
            extracted.backend = backend
            extracted.precondition_requirements = precondition_requirements
            extracted.requirements = requirements
            extracted.strategy = strategy
            extracted.model_options = model_options
            extracted.f_args = args
            extracted.f_kwargs = kwargs
            return extracted

        # Determine which overload was used:
        # - if there's args, the first arg must either be a `MelleaSession` or a `Context`
        # - otherwise, just check the kwargs for a "m" that is type `MelleaSession`
        using_session_overload = False
        if len(args) > 0:
            possible_session = args[0]
        else:
            possible_session = kwargs.get("m", None)
        if isinstance(possible_session, MelleaSession):
            using_session_overload = True

        # Call the appropriate function and let python handle the arg/kwarg extraction.
        try:
            if using_session_overload:
                extracted = _session_extract_args_and_kwargs(*args, **kwargs)
            else:
                extracted = _context_backend_extract_args_and_kwargs(*args, **kwargs)
        except TypeError as e:
            # Provide a clear error message when required mellea parameters are missing
            if "missing" in str(e) and (
                "context" in str(e) or "backend" in str(e) or "m" in str(e)
            ):
                raise TypeError(
                    "generative stub requires either a MelleaSession (m=...) or both a Context and Backend (context=..., backend=...) to be provided as the first argument(s)"
                ) from e

            # If it's not the expected err, simply re-raise it.
            raise e

        if len(extracted.f_args) > 0:
            raise TypeError(
                "generative stubs do not accept positional args from the decorated function; use keyword args instead"
            )

        return extracted

    def parts(self) -> list[Span]:
        """Return the constituent parts of this generative stub component.

        Includes the rendered arguments block (if arguments have been bound)
        and any requirements attached to this stub.

        Returns:
            list[Span]: List of argument blocks and requirements.
        """
        cs: list = []
        if self._arguments is not None:
            cs.append(self._arguments)
        cs.extend(self.requirements)
        return cs

    def copy_and_repair(self, repair_string: str) -> Self:
        """Copy this stub and attach feedback for the next attempt.

        Args:
            repair_string: Feedback describing failed requirements.

        Returns:
            A deep copy of the stub with the supplied feedback.
        """
        stub = deepcopy(self)
        stub._repair_string = repair_string
        return stub

    def format_for_llm(self) -> TemplateRepresentation:
        """Format this generative stub for the language model.

        Builds a `TemplateRepresentation` containing the function metadata
        (name, signature, docstring, return type), the bound arguments, any
        requirement descriptions, and the JSON shape the result must take.

        Returns:
            TemplateRepresentation: The formatted representation ready for the
            `Formatter` to render into a prompt.
        """
        return TemplateRepresentation(
            obj=self,
            args={
                "function": self._function._function_dict,
                "arguments": self._arguments,
                "requirements": [
                    r.description
                    for r in self.requirements
                    if r.description is not None
                    and r.description != ""
                    and not r.check_only
                ],  # Same conditions on requirements as in instruction.
                "result_shape": self._result_shape,
                "repair": self._repair_string,
            },
            tools=None,
            template_order=["*", "GenerativeStub"],
        )

    def _parse(self, computed: ModelOutputThunk) -> R:
        """Parse the model output. Returns the original function's return type."""
        function_response: FunctionResponse[R] = (
            self._response_model.model_validate_json(
                computed.value  # type: ignore
            )
        )

        return function_response.result

    def _unpack_act_output(
        self, out: Any, *, session_form: bool
    ) -> tuple[ModelOutputThunk, Context | None]:
        """Normalize the output of `act`/`aact` to `(response, context)`.

        `context` is `None` for the session form. When `out` is a `SamplingResult`
        whose strategy found no passing result, warns that the returned value may
        violate the requirements (the best failed attempt is still returned).
        """
        if not isinstance(out, SamplingResult):
            return (out, None) if session_form else out
        if not out.success:
            validations = (out.sample_validations or [[]])[out.result_index]
            unmet = [r.description or str(r) for r, v in validations if not bool(v)]
            warnings.warn(
                f"generative stub '{self._function._function_dict['name']}' returned "
                f"a value that did not satisfy its requirements after "
                f"{len(out.sample_generations)} attempt(s); unsatisfied requirement: {unmet}",
                RequirementsNotMetWarning,
                stacklevel=3,  # the caller of the stub
            )
        return out.result, (None if session_form else out.result_ctx)


class SyncGenerativeStub(GenerativeStub, Generic[P, R]):
    """A synchronous generative stub that blocks until the LLM response is ready.

    Returned by `@generative` when the decorated function is not a coroutine.
    `__call__` returns the parsed result directly (when a session is passed) or a
    `(result, context)` tuple (when a context and backend are passed).
    """

    @overload
    def __call__(
        self,
        context: Context,
        backend: Backend,
        precondition_requirements: list[Requirement | str] | None = None,
        requirements: list[Requirement | str] | None = None,
        strategy: SamplingStrategy | None = None,
        model_options: dict | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> tuple[R, Context]: ...

    @overload
    def __call__(
        self,
        m: MelleaSession,
        precondition_requirements: list[Requirement | str] | None = None,
        requirements: list[Requirement | str] | None = None,
        strategy: SamplingStrategy | None = None,
        model_options: dict | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R: ...

    def __call__(self, *args, **kwargs) -> tuple[R, Context] | R:
        """Call the generative stub.

        Args:
            m: MelleaSession: A mellea session (optional: must set context and backend if None)
            context: the Context object (optional: session must be set if None)
            backend: the backend used for generation (optional: session must be set if None)
            precondition_requirements: A list of requirements that the genstub inputs are validated against; does not use a sampling strategy.
            requirements: A list of requirements that the genstub output can be validated against.
            strategy: A SamplingStrategy that describes the strategy for validating and repairing/retrying. None means that no particular sampling strategy is used.
            model_options: Model options to pass to the backend.
            *args: Additional args to be passed to the func.
            **kwargs: Additional Kwargs to be passed to the func.

        Returns:
            Coroutine[Any, Any, R]: a coroutine that returns an object with the original return type of the function

        Raises:
            TypeError: if any of the original function's parameters were passed as positional args
            PreconditionException: if the precondition validation fails, catch the err to get the validation results

        Warns:
            RequirementsNotMetWarning: if a `strategy` is set and it runs out of attempts without satisfying `requirements`; the best of the failed attempts is still returned
        """
        extracted = self.extract_args_and_kwargs(*args, **kwargs)

        stub_copy = deepcopy(self)
        if extracted.requirements is not None:
            stub_copy.requirements = [reqify(r) for r in extracted.requirements]

        if extracted.precondition_requirements is not None:
            stub_copy.precondition_requirements = [
                ArgPreconditionRequirement(reqify(r))
                for r in extracted.precondition_requirements
            ]

        arguments = bind_function_arguments(self._function._func, **extracted.f_kwargs)
        if arguments:
            stub_args: list[Argument] = []
            for key, val in arguments.items():
                stub_args.append(get_argument(stub_copy._function._func, key, val))
            stub_copy._arguments = Arguments(stub_args)

        # Do precondition validation first.
        if stub_copy._arguments is not None:
            # Preconditions are judged over the arguments alone, so they get a fresh
            # context rather than the caller's/session's conversation history.
            # `SimpleContext` renders no conversation, which is what keeps the arguments
            # from reaching the judge twice: `ArgPreconditionRequirement`'s template
            # already inlines them in its `Arguments:` block, and a context that rendered
            # them would also emit them as an `assistant` turn.
            precondition_backend = (
                extracted.m.backend if extracted.m is not None else extracted.backend
            )
            # We know this isn't None from the `extract_args_and_kwargs` function.
            assert precondition_backend is not None
            val_results = mfuncs.validate(
                reqs=stub_copy.precondition_requirements,
                context=SimpleContext(),
                backend=precondition_backend,
                model_options=extracted.model_options,
                output=ModelOutputThunk(stub_copy._arguments.value),
            )

            # No retries if precondition validation fails.
            if not all(bool(val_result) for val_result in val_results):
                MelleaLogger.get_logger().error(
                    "generative stub arguments did not satisfy precondition requirements"
                )
                raise PreconditionException(
                    "generative stub arguments did not satisfy precondition requirements",
                    validation_results=val_results,
                )

        elif len(stub_copy.precondition_requirements) > 0:
            MelleaLogger.get_logger().warning(
                "calling a generative stub with precondition requirements but no args to validate the preconditions against; ignoring precondition validation"
            )

        # The stub renders its own requirements into the prompt regardless of
        # strategy, so only forward them to act when a strategy will validate
        # them. Passing them without a strategy would raise (see mfuncs.aact).
        forwarded_requirements = (
            stub_copy.requirements if extracted.strategy is not None else None
        )

        # With a strategy, request the `SamplingResult` so a failed validation loop
        # is surfaced (as a warning) instead of silently returning a failed attempt.
        sampled = extracted.strategy is not None
        if extracted.m is not None:
            out = extracted.m.act(
                stub_copy,
                requirements=forwarded_requirements,
                strategy=extracted.strategy,
                return_sampling_results=sampled,  # type: ignore[call-overload]
                format=self._response_model,
                model_options=extracted.model_options,
            )
        else:
            # We know these aren't None from the `extract_args_and_kwargs` function.
            assert extracted.context is not None
            assert extracted.backend is not None
            out = mfuncs.act(
                stub_copy,
                extracted.context,
                extracted.backend,
                requirements=forwarded_requirements,
                strategy=extracted.strategy,
                return_sampling_results=sampled,  # type: ignore[call-overload]
                format=self._response_model,
                model_options=extracted.model_options,
            )
        response, context = self._unpack_act_output(
            out, session_form=extracted.m is not None
        )

        # `parsed_repr` is the decorated function's return value, which may be `None`
        # when the return type admits it (e.g. `-> str | None`).
        result = cast(R, response.parsed_repr)
        if context is None:
            return result
        else:
            return result, context


class AsyncGenerativeStub(GenerativeStub, Generic[P, R]):
    """A generative stub component that generates asynchronously and returns a coroutine."""

    @overload
    def __call__(
        self,
        context: Context,
        backend: Backend,
        precondition_requirements: list[Requirement | str] | None = None,
        requirements: list[Requirement | str] | None = None,
        strategy: SamplingStrategy | None = None,
        model_options: dict | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Coroutine[Any, Any, tuple[R, Context]]: ...

    @overload
    def __call__(
        self,
        m: MelleaSession,
        precondition_requirements: list[Requirement | str] | None = None,
        requirements: list[Requirement | str] | None = None,
        strategy: SamplingStrategy | None = None,
        model_options: dict | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Coroutine[Any, Any, R]: ...

    def __call__(self, *args, **kwargs) -> Coroutine[Any, Any, tuple[R, Context] | R]:
        """Call the async generative stub.

        Args:
            m: MelleaSession: A mellea session (optional: must set context and backend if None)
            context: the Context object (optional: session must be set if None)
            backend: the backend used for generation (optional: session must be set if None)
            precondition_requirements: A list of requirements that the genstub inputs are validated against; does not use a sampling strategy.
            requirements: A list of requirements that the genstub output can be validated against.
            strategy: A SamplingStrategy that describes the strategy for validating and repairing/retrying. None means that no particular sampling strategy is used.
            model_options: Model options to pass to the backend.
            *args: Additional args to be passed to the func.
            **kwargs: Additional Kwargs to be passed to the func.

        Returns:
            Coroutine[Any, Any, R]: a coroutine that returns an object with the original return type of the function

        Raises:
            TypeError: if any of the original function's parameters were passed as positional args
            PreconditionException: if the precondition validation fails, catch the err to get the validation results

        Warns:
            RequirementsNotMetWarning: if a `strategy` is set and it runs out of attempts without satisfying `requirements`; the best of the failed attempts is still returned
        """
        extracted = self.extract_args_and_kwargs(*args, **kwargs)

        stub_copy = deepcopy(self)
        if extracted.requirements is not None:
            stub_copy.requirements = [reqify(r) for r in extracted.requirements]

        if extracted.precondition_requirements is not None:
            stub_copy.precondition_requirements = [
                ArgPreconditionRequirement(reqify(r))
                for r in extracted.precondition_requirements
            ]

        arguments = bind_function_arguments(self._function._func, **extracted.f_kwargs)
        if arguments:
            stub_args: list[Argument] = []
            for key, val in arguments.items():
                stub_args.append(get_argument(stub_copy._function._func, key, val))
            stub_copy._arguments = Arguments(stub_args)

        # AsyncGenerativeStubs are used with async functions. In order to support that behavior,
        # they must return a coroutine object.
        async def __async_call__() -> tuple[R, Context] | R:
            """Use async calls so that control flow doesn't get stuck here in async event loops."""
            # Do precondition validation first.
            if stub_copy._arguments is not None:
                # Preconditions are judged over the arguments alone, so they get a fresh
                # context rather than the caller's/session's conversation history.
                # `SimpleContext` renders no conversation, which is what keeps the
                # arguments from reaching the judge twice: `ArgPreconditionRequirement`'s
                # template already inlines them in its `Arguments:` block, and a context
                # that rendered them would also emit them as an `assistant` turn.
                precondition_backend = (
                    extracted.m.backend
                    if extracted.m is not None
                    else extracted.backend
                )
                # We know this isn't None from the `extract_args_and_kwargs` function.
                assert precondition_backend is not None
                val_results = await mfuncs.avalidate(
                    reqs=stub_copy.precondition_requirements,
                    context=SimpleContext(),
                    backend=precondition_backend,
                    model_options=extracted.model_options,
                    output=ModelOutputThunk(stub_copy._arguments.value),
                )

                # No retries if precondition validation fails.
                if not all(bool(val_result) for val_result in val_results):
                    MelleaLogger.get_logger().error(
                        "generative stub arguments did not satisfy precondition requirements"
                    )
                    raise PreconditionException(
                        "generative stub arguments did not satisfy precondition requirements",
                        validation_results=val_results,
                    )

            elif len(stub_copy.precondition_requirements) > 0:
                MelleaLogger.get_logger().warning(
                    "calling a generative stub with precondition requirements but no args to validate the preconditions against; ignoring precondition validation"
                )

            # The stub renders its own requirements into the prompt regardless of
            # strategy, so only forward them to aact when a strategy will validate
            # them. Passing them without a strategy would raise (see mfuncs.aact).
            forwarded_requirements = (
                stub_copy.requirements if extracted.strategy is not None else None
            )

            # With a strategy, request the `SamplingResult` so a failed validation
            # loop is surfaced (as a warning) instead of silently returning a failed
            # attempt.
            sampled = extracted.strategy is not None
            if extracted.m is not None:
                out = await extracted.m.aact(
                    stub_copy,
                    requirements=forwarded_requirements,
                    strategy=extracted.strategy,
                    return_sampling_results=sampled,  # type: ignore[call-overload]
                    format=self._response_model,
                    model_options=extracted.model_options,
                    await_result=True,
                )
            else:
                # We know these aren't None from the `extract_args_and_kwargs` function.
                assert extracted.context is not None
                assert extracted.backend is not None
                out = await mfuncs.aact(
                    stub_copy,
                    extracted.context,
                    extracted.backend,
                    requirements=forwarded_requirements,
                    strategy=extracted.strategy,
                    return_sampling_results=sampled,  # type: ignore[call-overload]
                    format=self._response_model,
                    model_options=extracted.model_options,
                    await_result=True,
                )
            response, context = self._unpack_act_output(
                out, session_form=extracted.m is not None
            )

            assert response.is_computed(), (
                "unexpectedly received uncomputed model output thunk in async generative stub"
            )
            # May be `None` when the return type admits it; see the sync path.
            result = cast(R, response.parsed_repr)
            if context is None:
                return result
            else:
                return result, context

        return __async_call__()


@overload
def generative(func: Callable[P, Awaitable[R]]) -> AsyncGenerativeStub[P, R]: ...  # type: ignore


@overload
def generative(func: Callable[P, R]) -> SyncGenerativeStub[P, R]: ...


def generative(func: Callable[P, R]) -> GenerativeStub[P, R]:
    """Convert a function into an AI-powered function.

    This decorator transforms a regular Python function into one that uses an LLM
    to generate outputs. The function's name, docstring, arguments, and return type
    are used to instruct the LLM to perform the task the function describes. The
    output is guaranteed to match the return type annotation using structured
    outputs and automatic validation.

    Notes:
    - Works with async functions as well.
    - Must pass all parameters for the original function as keyword args.
    - Most python type-hinters will not show the default values but will correctly infer them;
    this means that you can set default values in the decorated function and the only necessary values will be a session or a (context, backend).

    Tip: Write the function and docstring in the most Pythonic way possible, not
    like a prompt. This ensures the function is well-documented, easily understood,
    and familiar to any Python developer. The more natural and conventional your
    function definition, the better the AI will understand and perform it.

    The new function has the following additional args:
        *m*: MelleaSession: A mellea session (optional: must set context and backend if None)
        *context*: Context: the Context object (optional: session must be set if None)
        *backend*: Backend: the backend used for generation (optional: session must be set if None)
        *precondition_requirements*: list[Requirements | str] | None: A list of requirements that the genstub inputs are validated against; raises an err if not met.
        *requirements*: list[Requirement | str] | None: A list of requirements that the genstub output can be validated against.
        *strategy*: SamplingStrategy | None: A SamplingStrategy that describes the strategy for validating and repairing/retrying. None means that no particular sampling strategy is used.
        *model_options*: dict | None: Model options to pass to the backend.

    The requirements and validation for the generative function operate over a textual representation
    of the arguments / outputs (not their python objects).

    Args:
        func: Function with docstring and type hints. Implementation can be empty (...).

    Returns:
        An AI-powered function that generates responses using an LLM based on the
        original function's signature and docstring.

    Raises:
        ValueError: (raised by @generative) if the decorated function has a parameter name used by generative stubs
        ValidationError: (raised when calling the generative stub) if the generated output cannot be parsed into the expected return type. Typically happens when the token limit for the generated output results in invalid json.
        TypeError: (raised when calling the generative stub) if any of the original function's parameters were passed as positional args
        PreconditionException: (raised when calling the generative stub) if the precondition validation of the args fails; catch the exception to get the validation results

    Warns:
        RequirementsNotMetWarning: (emitted when calling the generative stub) if a `strategy` is set and it runs out of attempts without satisfying `requirements`. The best of the failed attempts is still returned.

    Examples:
        ```python
        >>> from mellea import generative, start_session
        >>> session = start_session()
        >>> @generative
        ... def summarize_text(text: str, max_words: int = 50) -> str:
        ...     '''Generate a concise summary of the input text.'''
        ...     ...
        >>>
        >>> summary = summarize_text(session, text="Long text...", max_words=30)

        >>> from typing import List
        >>> from dataclasses import dataclass
        >>>
        >>> @dataclass
        ... class Task:
        ...     title: str
        ...     priority: str
        ...     estimated_hours: float
        >>>
        >>> @generative
        ... async def create_project_tasks(project_desc: str, count: int) -> List[Task]:
        ...     '''Generate a list of realistic tasks for a project.
        ...
        ...     Args:
        ...         project_desc: Description of the project
        ...         count: Number of tasks to generate
        ...
        ...     Returns:
        ...         List of tasks with titles, priorities, and time estimates
        ...     '''
        ...     ...
        >>>
        >>> tasks = await create_project_tasks(session, project_desc="Build a web app", count=5)

        >>> @generative
        ... def analyze_code_quality(code: str) -> Dict[str, Any]:
        ...     '''Analyze code quality and provide recommendations.
        ...
        ...     Args:
        ...         code: Source code to analyze
        ...
        ...     Returns:
        ...         Dictionary containing:
        ...         - score: Overall quality score (0-100)
        ...         - issues: List of identified problems
        ...         - suggestions: List of improvement recommendations
        ...         - complexity: Estimated complexity level
        ...     '''
        ...     ...
        >>>
        >>> analysis = analyze_code_quality(
        ...     session,
        ...     code="def factorial(n): return n * factorial(n-1)",
        ...     model_options={"temperature": 0.3}
        ... )

        >>> @dataclass
        ... class Thought:
        ...     title: str
        ...     body: str
        >>>
        >>> @generative
        ... def generate_chain_of_thought(problem: str, steps: int = 5) -> List[Thought]:
        ...     '''Generate a step-by-step chain of thought for solving a problem.
        ...
        ...     Args:
        ...         problem: The problem to solve or question to answer
        ...         steps: Maximum number of reasoning steps
        ...
        ...     Returns:
        ...         List of reasoning steps, each with a title and detailed body
        ...     '''
        ...     ...
        >>>
        >>> reasoning = generate_chain_of_thought(session, problem="How to optimize a slow database query?")
        ```
    """
    if inspect.iscoroutinefunction(func):
        return AsyncGenerativeStub(func)
    else:
        return SyncGenerativeStub(func)


# Export the decorator as the interface. Export the specific exception for debugging.
__all__ = ["PreconditionException", "RequirementsNotMetWarning", "generative"]
