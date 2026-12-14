# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""`Intrinsic` component for invoking fine-tuned adapter capabilities.

An `Intrinsic` component references a named adapter from Mellea's intrinsic catalog
and transforms a chat completion request — typically by injecting new messages,
modifying model parameters, or applying structured output constraints. It must be
paired with a backend that supports adapter loading (e.g. `LocalHFBackend` with a
composed `Adapter` — see `mellea.backends.adapters` — attached via `add_adapter`).
"""

from ....backends.adapters import fetch_intrinsic_metadata
from ....backends.adapters.catalog import IntrinsicsCatalogEntry
from ....core import Component, ModelOutputThunk, Span, TemplateRepresentation


class Intrinsic(Component[str]):
    """A component representing an intrinsic fine-tuned adapter capability.

    Intrinsics transform a chat completion request by injecting messages,
    modifying model parameters, or applying structured output constraints.
    Must be paired with a backend that supports adapter loading.

    The backend runs the adapter registered under `intrinsic_name`; to choose its
    type, register it first with `backend.resolve_adapter(name, adapter_types=...)`.

    Args:
        intrinsic_name (str): The user-visible name of the intrinsic. A name
            outside Mellea's intrinsics catalog (a custom adapter function)
            must be registered with the backend before use.
        intrinsic_kwargs (dict | None): Optional keyword arguments required by
            the intrinsic at invocation time.
        io_config (dict | None): The `io.yaml` the call declares, for an
            adapter function that has no adapter yet (an `AdapterFunction`
            before training). A backend's `render_request` renders the call
            with it when no adapter of this name is registered; generating
            still needs a registered adapter, whose own `io.yaml` then wins.

    Attributes:
        metadata: The intrinsic metadata fetched from the catalog, or a
            synthetic entry for a name outside it.
            For that synthetic entry, `metadata.repo_id` is `""`,
            `metadata.revision` is `"not-a-catalog-entry"`, and
            `metadata.adapter_types` is `()` — this class never reads these
            fields itself, but code that does (e.g. after reaching in via
            `intrinsic.metadata.repo_id`) should treat an empty `repo_id` as
            "no catalog entry", not as a real value.
        intrinsic_kwargs (dict): Keyword arguments passed to the intrinsic.
        io_config (dict | None): The `io.yaml` the call declares, if any.
        intrinsic_name (str): User-visible name of this intrinsic (property).
    """

    def __init__(
        self,
        intrinsic_name: str,
        intrinsic_kwargs: dict | None = None,
        io_config: dict | None = None,
    ) -> None:
        """Initialize Intrinsic by fetching metadata for the named intrinsic from the catalog."""
        try:
            self.metadata = fetch_intrinsic_metadata(intrinsic_name)
        except ValueError:
            # A custom, non-catalog adapter function. "not-a-catalog-entry"
            # (rather than "unpinned") avoids colliding with the
            # `mellea.adapter_function.*` telemetry sentinel, which already
            # uses the string "unpinned" to mean "revision is None" for a
            # real, catalog-resolvable adapter — a different situation from
            # this synthetic entry having no revision concept at all.
            self.metadata = IntrinsicsCatalogEntry(
                name=intrinsic_name,
                repo_id="",
                revision="not-a-catalog-entry",
                adapter_types=(),
            )
        if intrinsic_kwargs is None:
            intrinsic_kwargs = {}
        self.intrinsic_kwargs = intrinsic_kwargs
        self.io_config = io_config

    @property
    def intrinsic_name(self):
        """User-visible name of this intrinsic."""
        return self.metadata.name

    def parts(self) -> list[Span]:
        """Return the constituent parts of this intrinsic component.

        Will need to be implemented by subclasses since not all intrinsics
        produce text or message output.

        Returns:
            list[Span]: Always an empty list for the base class.
        """
        return []  # TODO revisit this.

    def format_for_llm(self) -> TemplateRepresentation | str:
        """Not implemented for the base `Intrinsic` class.

        `Intrinsic` components are intended to be used as the *action* passed
        directly to the backend, not as a part of the context rendered by the
        formatter.

        Returns:
            TemplateRepresentation | str: Never returns; always raises.

        Raises:
            NotImplementedError: Always, because `Intrinsic` does not
                implement `format_for_llm` by default.
        """
        raise NotImplementedError(
            "`Intrinsic` doesn't implement format_for_llm by default. You should only "
            "use an `Intrinsic` as the action and not as a part of the context."
        )

    def _parse(self, computed: ModelOutputThunk) -> str:
        """Parse the model output. Returns string value for now."""
        return computed.value if computed.value is not None else ""
