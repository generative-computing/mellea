# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenTelemetry logging instrumentation for Mellea.

Provides log export using OpenTelemetry Logs API with OTLP exporter support.

Configuration via environment variables:
- MELLEA_LOGS_OTLP: Enable OTLP log exporter (default: false)
- OTEL_EXPORTER_OTLP_LOGS_ENDPOINT: Log-specific endpoint (optional, overrides general)
- OTEL_EXPORTER_OTLP_ENDPOINT: General endpoint for all signals (fallback)
- OTEL_SERVICE_NAME: Service name for logs (default: mellea)

Example:
    export MELLEA_LOGS_OTLP=true
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317

Under `opentelemetry-instrument`, an OpenTelemetry `LoggingHandler` is already on
the root logger and exports every record that propagates to it. Mellea's own handler
then stands aside (`_DeferToRootOtelHandler`), so each record is exported once.

Programmatic usage:
    from mellea.telemetry.logging import get_otlp_log_handler
    import logging

    logger = logging.getLogger("my_logger")
    handler = get_otlp_log_handler()
    if handler:
        logger.addHandler(handler)
        logger.info("This log will be exported via OTLP")
"""

import logging
import os
import warnings
from typing import Any

# Try to import OpenTelemetry, but make it optional
_OTEL_IMPORT_ERROR: ImportError | None = None
try:
    # opentelemetry-sdk 1.46 removed its LoggingHandler; this package now provides it.
    from opentelemetry.instrumentation.logging.handler import LoggingHandler
    from opentelemetry.sdk.resources import Resource

    try:  # Stable module paths, opentelemetry-sdk >= 1.46
        from opentelemetry.exporter.otlp.proto.grpc.log_exporter import OTLPLogExporter
        from opentelemetry.logs import get_logger_provider, set_logger_provider
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
    except ImportError:  # opentelemetry-sdk 1.41-1.45
        from opentelemetry._logs import get_logger_provider, set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

    _OTEL_AVAILABLE = True
except ImportError as e:
    _OTEL_AVAILABLE = False
    _OTEL_IMPORT_ERROR = e


def _describe_import_error() -> str:
    """Describe the failed import, including the stable-path error behind a failed fallback."""
    err = _OTEL_IMPORT_ERROR
    if err is not None and isinstance(err.__context__, ImportError):
        return f"{err.__context__} (fallback: {err})"
    return str(err)


def _root_has_otel_handler() -> bool:
    """Return whether an OpenTelemetry `LoggingHandler` is on the root logger.

    `opentelemetry-instrument` puts one there. Matched by name and module so the
    SDK's deprecated handler counts too, without importing it.
    """
    return any(
        type(h).__name__ == "LoggingHandler"
        and type(h).__module__.startswith("opentelemetry.")
        for h in logging.getLogger().handlers
    )


class _DeferToRootOtelHandler(logging.Filter):
    """Drop records from Mellea's OTLP handler that a root OpenTelemetry handler exports.

    Checked per record, so a root handler added after Mellea's (for example by
    `LoggingInstrumentor().instrument()` in application code) is honoured too.
    Warns once when it first stands aside.

    Args:
        logger: The logger the filtered handler is attached to.
    """

    def __init__(self, logger: logging.Logger) -> None:
        """Bind the filter to the logger whose propagation decides deferral."""
        super().__init__()
        self._logger = logger
        self._warned = False

    def filter(self, record: logging.LogRecord) -> bool:
        """Return `False` when the record reaches a root OpenTelemetry handler.

        Args:
            record: The log record being handled.

        Returns:
            Whether Mellea's handler should export the record.
        """
        if not (self._logger.propagate and _root_has_otel_handler()):
            return True
        if not self._warned:
            self._warned = True
            warnings.warn(
                "MELLEA_LOGS_OTLP is enabled, but an OpenTelemetry LoggingHandler is "
                "already on the root logger (for example from opentelemetry-instrument). "
                "Mellea's logs are exported through that handler and its configuration "
                "(OTEL_LOGS_EXPORTER), not by Mellea. Set "
                "OTEL_PYTHON_LOG_AUTO_INSTRUMENTATION=false to have Mellea export them.",
                UserWarning,
            )
        return False


def _setup_logger_provider() -> Any:
    """Set up the LoggerProvider with OTLP exporter.

    Reads endpoint and service-name env vars at call time so that env changes
    made after module import (e.g. in tests) are respected.

    Returns:
        LoggerProvider instance or None if OpenTelemetry is not available or
        no endpoint is configured.
    """
    if not _OTEL_AVAILABLE:
        return None

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")
    if not endpoint:
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        warnings.warn(
            "OTLP logs exporter is enabled (MELLEA_LOGS_OTLP=true) but no endpoint is configured. "
            "Set OTEL_EXPORTER_OTLP_LOGS_ENDPOINT or OTEL_EXPORTER_OTLP_ENDPOINT to export logs.",
            UserWarning,
            stacklevel=3,
        )
        return None

    service_name = os.getenv("OTEL_SERVICE_NAME", "mellea")
    resource = Resource.create({"service.name": service_name})  # type: ignore
    logger_provider = LoggerProvider(resource=resource)  # type: ignore

    try:
        otlp_exporter = OTLPLogExporter(endpoint=endpoint)  # type: ignore
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(otlp_exporter)  # type: ignore
        )
    except Exception as e:
        warnings.warn(
            f"Failed to initialize OTLP logs exporter: {e}. "
            "Logs will not be exported via OTLP.",
            UserWarning,
            stacklevel=3,
        )
        return None

    # Install globally only if nothing real is installed yet: the API refuses to
    # override a set provider, and a root handler bound to the proxy then
    # exports through this one.
    if not isinstance(get_logger_provider(), LoggerProvider):  # type: ignore
        set_logger_provider(logger_provider)  # type: ignore
    return logger_provider


# Lazily initialised on first call to get_otlp_log_handler().
_logger_provider: Any = None
_logger_provider_initialised: bool = False


def get_otlp_log_handler() -> Any:
    """Get an OTLP logging handler for Python's logging module.

    The logger provider is initialised on the first call so that environment
    variables set after module import (e.g. `MELLEA_LOGS_OTLP`) are
    respected without requiring a module reload.

    If your logger propagates to a root logger that already has an
    OpenTelemetry `LoggingHandler` (as under `opentelemetry-instrument`),
    records are exported by both handlers; attach this one only to loggers
    that don't propagate there.

    Returns:
        LoggingHandler instance if OTLP logging is enabled and configured,
        None otherwise.

    Example:
        import logging
        from mellea.telemetry.logging import get_otlp_log_handler

        logger = logging.getLogger("my_app")
        handler = get_otlp_log_handler()
        if handler:
            logger.addHandler(handler)
            logger.info("This log will be exported via OTLP")
    """
    global _logger_provider, _logger_provider_initialised
    if not _logger_provider_initialised:
        _logger_provider_initialised = True
        otlp_raw = os.getenv("MELLEA_LOGS_OTLP")
        logs_otlp = (otlp_raw or "").lower() in ("true", "1", "yes")
        if logs_otlp and not _OTEL_AVAILABLE:
            warnings.warn(
                "OTLP logs exporter is enabled (MELLEA_LOGS_OTLP=true) but OpenTelemetry "
                f"log export could not be imported: {_describe_import_error()}. "
                "Install it with: pip install 'mellea[telemetry]'. "
                "Logs will not be exported via OTLP.",
                UserWarning,
                stacklevel=2,
            )
        elif logs_otlp:
            _logger_provider = _setup_logger_provider()

    if _logger_provider is None:
        return None

    try:
        handler = LoggingHandler(logger_provider=_logger_provider)  # type: ignore
        return handler
    except Exception as e:
        warnings.warn(
            f"Failed to create OTLP logging handler: {e}. "
            "Logs will not be exported via OTLP.",
            UserWarning,
            stacklevel=2,
        )
        return None
