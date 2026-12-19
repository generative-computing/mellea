# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""OTLP protocol and endpoint resolution shared by tracing, metrics and logging."""

from __future__ import annotations

import os
import warnings

_SUPPORTED_PROTOCOLS = ("grpc", "http/protobuf")


def otlp_protocol(signal: str) -> str:
    """Resolve the OTLP transport for one signal from the standard env vars.

    The signal-specific variable wins over `OTEL_EXPORTER_OTLP_PROTOCOL`. Values
    are stripped and case-insensitive, and empty values count as unset. An unsupported value
    (including the optional `http/json`) warns and is ignored, so the next
    variable or the `grpc` default applies.

    Args:
        signal: `traces`, `metrics` or `logs`.

    Returns:
        `grpc` or `http/protobuf`.
    """
    for name in (
        f"OTEL_EXPORTER_OTLP_{signal.upper()}_PROTOCOL",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
    ):
        value = os.getenv(name, "").strip().lower()
        if not value:
            continue
        if value in _SUPPORTED_PROTOCOLS:
            return value
        warnings.warn(
            f"Unsupported OTLP protocol {name}={value!r}; ignoring it. "
            f"Supported values: {', '.join(_SUPPORTED_PROTOCOLS)}.",
            UserWarning,
            stacklevel=2,
        )
    return "grpc"


def otlp_endpoint(signal: str, protocol: str) -> str | None:
    """Resolve the OTLP endpoint for one signal from the standard env vars.

    The signal-specific endpoint is a complete URL and is used as-is. For
    `http/protobuf`, `OTEL_EXPORTER_OTLP_ENDPOINT` is a base URL and gets
    `v1/<signal>` appended, as the OTLP exporter spec requires.

    Args:
        signal: `traces`, `metrics` or `logs`.
        protocol: The transport returned by `otlp_protocol`.

    Returns:
        The endpoint to pass to the exporter, or None if none is configured.
    """
    endpoint = os.getenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT")
    if endpoint:
        return endpoint
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint or protocol != "http/protobuf":
        return endpoint or None
    # The HTTP exporters only append this path when they read the env var
    # themselves; Mellea passes `endpoint=`, so it has to build the full URL.
    return endpoint + ("" if endpoint.endswith("/") else "/") + f"v1/{signal}"
