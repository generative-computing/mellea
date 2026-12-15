# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenTelemetry logging instrumentation."""

import importlib.util
import logging
from unittest.mock import call, patch

import pytest

import mellea.telemetry.logging as mlogging
from test.telemetry.conftest import reset_logging_state


def _telemetry_extra_installed() -> bool:
    try:
        return importlib.util.find_spec("opentelemetry.sdk") is not None
    except ModuleNotFoundError:
        return False


# Skip only when the SDK is absent. With the SDK present, a failed import in
# mellea.telemetry.logging is a bug and must fail these tests, not skip them.
pytestmark = pytest.mark.skipif(
    not _telemetry_extra_installed(), reason="telemetry extra not installed"
)


def test_otlp_log_imports_available_when_sdk_installed():
    """mellea.telemetry.logging imports its OTLP log classes when the SDK is installed."""
    assert mlogging._OTEL_AVAILABLE, (
        "opentelemetry-sdk is installed but mellea.telemetry.logging failed to "
        f"import its OTLP log classes: {getattr(mlogging, '_OTEL_IMPORT_ERROR', None)!r}"
    )


@pytest.fixture
def clean_logging_env(monkeypatch):
    """Clean logging environment variables before each test."""
    monkeypatch.delenv("MELLEA_LOGS_OTLP", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    reset_logging_state()
    yield
    reset_logging_state()


@pytest.fixture
def enable_otlp_logging(monkeypatch):
    """Enable OTLP logging with endpoint for tests."""
    monkeypatch.setenv("MELLEA_LOGS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    reset_logging_state()
    yield
    reset_logging_state()


# Configuration Tests


def test_otlp_logging_disabled_by_default(clean_logging_env):
    """Test that OTLP logging is disabled by default."""
    from mellea.telemetry.logging import get_otlp_log_handler

    handler = get_otlp_log_handler()
    assert handler is None


def test_otlp_logging_enabled_with_env_var(enable_otlp_logging):
    """Test that OTLP logging can be enabled via environment variable."""
    from mellea.telemetry.logging import get_otlp_log_handler

    handler = get_otlp_log_handler()
    assert handler is not None
    assert isinstance(handler, mlogging.LoggingHandler)


def test_otlp_logging_enabled_without_endpoint_warns(monkeypatch, clean_logging_env):
    """Test that enabling OTLP without endpoint produces warning on first handler request."""
    monkeypatch.setenv("MELLEA_LOGS_OTLP", "true")
    # No endpoint set
    reset_logging_state()

    from mellea.telemetry.logging import get_otlp_log_handler

    with pytest.warns(UserWarning, match="no endpoint is configured"):
        handler = get_otlp_log_handler()

    assert handler is None


def test_otlp_logging_with_various_truthy_values(monkeypatch, clean_logging_env):
    """Test that various truthy values enable OTLP logging."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")

    for value in ["true", "True", "TRUE", "1", "yes", "Yes", "YES"]:
        monkeypatch.setenv("MELLEA_LOGS_OTLP", value)
        reset_logging_state()

        from mellea.telemetry.logging import get_otlp_log_handler

        handler = get_otlp_log_handler()
        assert handler is not None, f"Failed for value: {value}"


def test_logs_specific_endpoint_takes_precedence(monkeypatch, clean_logging_env):
    """Test that OTEL_EXPORTER_OTLP_LOGS_ENDPOINT takes precedence over the general endpoint."""
    monkeypatch.setenv("MELLEA_LOGS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://localhost:4318/logs")
    reset_logging_state()

    import mellea.telemetry.logging

    with patch(
        "mellea.telemetry.logging.OTLPLogExporter", wraps=mlogging.OTLPLogExporter
    ) as mock_exporter:
        mellea.telemetry.logging.get_otlp_log_handler()
        # The logs-specific endpoint must be passed to the exporter, not the general one
        assert mock_exporter.call_args == call(endpoint="http://localhost:4318/logs")


# Handler Integration Tests


def test_get_otlp_log_handler_can_be_added_to_logger(enable_otlp_logging):
    """Test that OTLP handler can be added to a Python logger."""
    from mellea.telemetry.logging import get_otlp_log_handler

    logger = logging.getLogger("test_logger")
    handler = get_otlp_log_handler()

    assert handler is not None
    logger.addHandler(handler)

    # Verify handler was added
    assert handler in logger.handlers

    # Clean up
    logger.removeHandler(handler)


# MelleaLogger Integration Tests


def test_fancy_logger_includes_otlp_handler_when_enabled(enable_otlp_logging):
    """Test that MelleaLogger includes OTLP handler when enabled."""
    from mellea.core.utils import MelleaLogger

    logger = MelleaLogger.get_logger()

    # Check that logger has handlers
    assert len(logger.handlers) > 0

    # Check if any handler is a LoggingHandler (OTLP)
    has_otlp_handler = any(
        isinstance(h, mlogging.LoggingHandler) for h in logger.handlers
    )
    assert has_otlp_handler, "MelleaLogger should have OTLP handler when enabled"


def test_fancy_logger_works_without_otlp(clean_logging_env):
    """Test that MelleaLogger works normally when OTLP is disabled."""
    from mellea.core.utils import MelleaLogger

    logger = MelleaLogger.get_logger()

    # Should still have at least a console handler
    assert len(logger.handlers) >= 1

    # Should not have OTLP handler
    has_otlp_handler = any(
        isinstance(h, mlogging.LoggingHandler) for h in logger.handlers
    )
    assert not has_otlp_handler, (
        "MelleaLogger should not have OTLP handler when disabled"
    )

    # Verify logger can log messages (backward compatibility)
    logger.info("Test message")


# Import Failure Tests


def test_otlp_enabled_warns_when_imports_unavailable(monkeypatch, enable_otlp_logging):
    """MELLEA_LOGS_OTLP=true with the OTLP imports missing warns instead of failing silently."""
    monkeypatch.setattr(mlogging, "_OTEL_AVAILABLE", False)
    monkeypatch.setattr(
        mlogging,
        "_OTEL_IMPORT_ERROR",
        ModuleNotFoundError("No module named 'opentelemetry.instrumentation.logging'"),
        raising=False,
    )

    with pytest.warns(UserWarning) as record:
        handler = mlogging.get_otlp_log_handler()

    assert handler is None
    messages = [str(w.message) for w in record if "MELLEA_LOGS_OTLP" in str(w.message)]
    assert len(messages) == 1
    assert "opentelemetry.instrumentation.logging" in messages[0]
    assert "mellea[telemetry]" in messages[0]


def test_import_warning_names_stable_path_error_behind_failed_fallback(
    monkeypatch, enable_otlp_logging
):
    """When both import paths fail, the warning names the stable-path error too."""
    stable = ModuleNotFoundError("No module named 'opentelemetry.logs'")
    fallback = ModuleNotFoundError("No module named 'opentelemetry._logs'")
    fallback.__context__ = stable
    monkeypatch.setattr(mlogging, "_OTEL_AVAILABLE", False)
    monkeypatch.setattr(mlogging, "_OTEL_IMPORT_ERROR", fallback, raising=False)

    with pytest.warns(UserWarning, match=r"opentelemetry\.logs.*opentelemetry\._logs"):
        mlogging.get_otlp_log_handler()


def test_otlp_disabled_does_not_warn_when_imports_unavailable(
    monkeypatch, clean_logging_env, recwarn
):
    """Without MELLEA_LOGS_OTLP, a missing telemetry extra stays silent."""
    monkeypatch.setattr(mlogging, "_OTEL_AVAILABLE", False)

    assert mlogging.get_otlp_log_handler() is None
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


# Auto-instrumentation Tests


def _sdk_logs():
    try:
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import (
            InMemoryLogRecordExporter,
            SimpleLogRecordProcessor,
        )
    except ImportError:  # opentelemetry-sdk < 1.46
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import (
            InMemoryLogRecordExporter,
            SimpleLogRecordProcessor,
        )
    return LoggerProvider, InMemoryLogRecordExporter, SimpleLogRecordProcessor


@pytest.fixture
def otel_sink():
    """One in-memory sink for both mellea's exporter and a root OpenTelemetry handler.

    Yields the exporter and a function that puts a `LoggingHandler` on the root
    logger, as `opentelemetry-instrument` does.
    """
    LoggerProvider, InMemoryLogRecordExporter, SimpleLogRecordProcessor = _sdk_logs()
    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    root = logging.getLogger()
    added = []

    def add_root_handler():
        handler = mlogging.LoggingHandler(logger_provider=provider)
        root.addHandler(handler)
        added.append(handler)

    with patch.object(mlogging, "OTLPLogExporter", lambda endpoint: exporter):
        yield exporter, add_root_handler
    for handler in added:
        root.removeHandler(handler)
    provider.shutdown()


def _exported_count(exporter, body):
    if mlogging._logger_provider is not None:
        mlogging._logger_provider.force_flush()
    bodies = [getattr(r, "log_record", r).body for r in exporter.get_finished_logs()]
    return bodies.count(body)


def test_record_exported_once_without_root_otel_handler(enable_otlp_logging, otel_sink):
    """Positive control: with no root handler, mellea's own handler exports the record."""
    from mellea.core.utils import MelleaLogger

    exporter, _ = otel_sink
    MelleaLogger.get_logger().warning("solo probe")

    assert _exported_count(exporter, "solo probe") == 1


def test_record_exported_once_when_root_has_otel_handler(
    enable_otlp_logging, otel_sink
):
    """A mellea record goes out once, with a warning, when the root already exports it."""
    from mellea.core.utils import MelleaLogger

    exporter, add_root_handler = otel_sink
    add_root_handler()
    logger = MelleaLogger.get_logger()

    with pytest.warns(UserWarning, match="already on the root logger"):
        logger.warning("dedupe probe")
    logger.warning("dedupe probe two")

    assert _exported_count(exporter, "dedupe probe") == 1
    assert _exported_count(exporter, "dedupe probe two") == 1


def test_record_exported_once_when_root_handler_added_later(
    enable_otlp_logging, otel_sink
):
    """A root handler added after MelleaLogger is built still doesn't double-export."""
    from mellea.core.utils import MelleaLogger

    exporter, add_root_handler = otel_sink
    logger = MelleaLogger.get_logger()
    add_root_handler()

    with pytest.warns(UserWarning, match="already on the root logger"):
        logger.warning("late probe")

    assert _exported_count(exporter, "late probe") == 1


def test_get_otlp_log_handler_returned_when_root_has_otel_handler(
    enable_otlp_logging, otel_sink
):
    """The public factory still returns a handler, for loggers that don't propagate."""
    _, add_root_handler = otel_sink
    add_root_handler()

    assert isinstance(mlogging.get_otlp_log_handler(), mlogging.LoggingHandler)


def test_logger_provider_not_installed_over_existing_sdk_provider(
    monkeypatch, enable_otlp_logging
):
    """An SDK provider already set globally (as by opentelemetry-instrument) is left alone."""
    LoggerProvider, _, _ = _sdk_logs()
    monkeypatch.setattr(mlogging, "get_logger_provider", lambda: LoggerProvider())
    with patch.object(mlogging, "set_logger_provider") as set_provider:
        assert mlogging.get_otlp_log_handler() is not None
    set_provider.assert_not_called()


def test_logger_provider_installed_over_proxy_provider(
    monkeypatch, enable_otlp_logging
):
    """With no SDK provider set globally, mellea's provider is installed."""
    monkeypatch.setattr(mlogging, "get_logger_provider", lambda: object())
    with patch.object(mlogging, "set_logger_provider") as set_provider:
        assert mlogging.get_otlp_log_handler() is not None
    set_provider.assert_called_once_with(mlogging._logger_provider)
