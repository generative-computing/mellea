# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenTelemetry metrics instrumentation."""

from typing import Any
from unittest.mock import patch

import pytest

from test.telemetry.conftest import reset_metrics_state

# Check if OpenTelemetry is available
try:
    from opentelemetry import metrics
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not OTEL_AVAILABLE, reason="OpenTelemetry not installed"
)


def _setup_metrics_capturing_provider_kwargs() -> dict[str, Any]:
    """Re-run metrics setup and return the kwargs it passed to `MeterProvider`.

    The SDK keeps readers and resource on private attributes whose layout
    changes between releases, so read them at the constructor instead.
    """
    with patch("mellea.telemetry.metrics.MeterProvider", wraps=MeterProvider) as mp:
        reset_metrics_state()
    mp.assert_called_once()
    return dict(mp.call_args.kwargs)


@pytest.fixture
def clean_metrics_env(monkeypatch):
    """Clean metrics environment variables before each test."""
    monkeypatch.delenv("MELLEA_METRICS_ENABLED", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_CONSOLE", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_OTLP", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_PROMETHEUS", raising=False)
    monkeypatch.delenv("OTEL_METRIC_EXPORT_INTERVAL", raising=False)
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    reset_metrics_state()
    yield
    reset_metrics_state()


@pytest.fixture
def enable_metrics(monkeypatch):
    """Enable metrics for tests."""
    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    # Clear other env vars to prevent user-set values from leaking in
    monkeypatch.delenv("MELLEA_METRICS_CONSOLE", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_OTLP", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_PROMETHEUS", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_METRIC_EXPORT_INTERVAL", raising=False)
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    reset_metrics_state()
    yield
    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "false")
    reset_metrics_state()


@pytest.fixture
def shutdown_meter_provider():
    """Shut down the MeterProvider after tests that reload with real exporters enabled.

    Prevents PeriodicExportingMetricReader background threads from firing after
    pytest closes stdout (60 s default interval).
    """
    yield
    import mellea.telemetry.metrics as _m

    if _m._meter_provider is not None:
        _m._meter_provider.shutdown()


# Configuration Tests


def test_metrics_disabled_by_default(clean_metrics_env):
    """Test that metrics are disabled by default."""
    from mellea.telemetry.metrics import is_metrics_enabled

    assert not is_metrics_enabled()


def test_metrics_enabled_with_env_var(enable_metrics):
    """Test that metrics can be enabled via environment variable."""
    from mellea.telemetry.metrics import is_metrics_enabled

    assert is_metrics_enabled()


def test_metrics_enabled_with_various_truthy_values(monkeypatch, clean_metrics_env):
    """Test that various truthy values enable metrics."""
    for value in ["true", "True", "TRUE", "1", "yes", "Yes", "YES"]:
        monkeypatch.setenv("MELLEA_METRICS_ENABLED", value)
        reset_metrics_state()
        from mellea.telemetry.metrics import is_metrics_enabled

        assert is_metrics_enabled(), f"Failed for value: {value}"


def test_metrics_disabled_with_falsy_values(monkeypatch, clean_metrics_env):
    """Test that falsy values keep metrics disabled."""
    for value in ["false", "False", "FALSE", "0", "no", "No", "NO", ""]:
        monkeypatch.setenv("MELLEA_METRICS_ENABLED", value)
        reset_metrics_state()
        from mellea.telemetry.metrics import is_metrics_enabled

        assert not is_metrics_enabled(), f"Failed for value: {value}"


# Initialization Tests


def test_meter_provider_not_created_when_disabled(clean_metrics_env):
    """Test that MeterProvider is not created when metrics are disabled."""
    from mellea.telemetry.metrics import _meter_provider

    assert _meter_provider is None


def test_meter_reused_across_instruments(enable_metrics):
    """Test that the same meter is reused for multiple instruments."""
    from mellea.telemetry.metrics import (
        _meter,
        create_counter,
        create_histogram,
        create_up_down_counter,
    )

    create_counter("test.counter")
    create_histogram("test.histogram")
    create_up_down_counter("test.updown")

    # All should use the same meter instance
    from mellea.telemetry.metrics import _meter

    assert _meter is not None


def test_meter_remains_functional_after_repeated_resets(monkeypatch):
    """Recordings via `_meter` must keep landing in the active reader after reset cycles."""
    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.delenv("MELLEA_METRICS_CONSOLE", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_OTLP", raising=False)
    monkeypatch.delenv("MELLEA_METRICS_PROMETHEUS", raising=False)

    from mellea.telemetry import metrics as metrics_module

    readers: list[InMemoryMetricReader] = []

    def fake_setup_meter_provider() -> MeterProvider:
        reader = InMemoryMetricReader()
        readers.append(reader)
        provider = MeterProvider(metric_readers=[reader])
        # Must call set_meter_provider — its 2nd+ no-op is the bug trigger.
        from opentelemetry import metrics as otel_metrics

        otel_metrics.set_meter_provider(provider)
        return provider

    monkeypatch.setattr(
        metrics_module, "_setup_meter_provider", fake_setup_meter_provider
    )

    for cycle in range(3):
        reset_metrics_state()
        metrics_module.record_token_usage_metrics(
            input_tokens=10, output_tokens=5, model="m", provider="p", operation="chat"
        )
        metrics_module._meter_provider.force_flush()
        data = readers[-1].get_metrics_data()
        recorded = [
            m.name
            for rm in data.resource_metrics
            for sm in rm.scope_metrics
            for m in sm.metrics
        ]
        assert "gen_ai.client.token.usage" in recorded, (
            f"cycle {cycle}: token recording vanished — _meter is bound to "
            f"a stale/shutdown MeterProvider"
        )

    reset_metrics_state()


# Instrument Creation Tests


def test_create_counter(enable_metrics):
    """Test creating a counter instrument."""
    from mellea.telemetry.metrics import create_counter

    counter = create_counter(
        "test.requests.total", description="Total requests", unit="1"
    )

    assert counter is not None
    assert hasattr(counter, "add")


def test_create_histogram(enable_metrics):
    """Test creating a histogram instrument."""
    from mellea.telemetry.metrics import create_histogram

    histogram = create_histogram(
        "test.request.duration", description="Request duration", unit="ms"
    )

    assert histogram is not None
    assert hasattr(histogram, "record")


def test_create_up_down_counter(enable_metrics):
    """Test creating an up-down counter instrument."""
    from mellea.telemetry.metrics import create_up_down_counter

    counter = create_up_down_counter(
        "test.sessions.active", description="Active sessions", unit="1"
    )

    assert counter is not None
    assert hasattr(counter, "add")


# No-op Tests


def test_instruments_are_noop_when_disabled(clean_metrics_env):
    """Test that instruments are no-op when metrics are disabled."""
    from mellea.telemetry.metrics import (
        create_counter,
        create_histogram,
        create_up_down_counter,
    )

    counter = create_counter("test.counter")
    histogram = create_histogram("test.histogram")
    updown = create_up_down_counter("test.updown")

    # Should be no-op instances
    assert counter.__class__.__name__ == "_NoOpCounter"
    assert histogram.__class__.__name__ == "_NoOpHistogram"
    assert updown.__class__.__name__ == "_NoOpUpDownCounter"


def test_noop_counter_methods_dont_raise(clean_metrics_env):
    """Test that no-op counter methods don't raise exceptions."""
    from mellea.telemetry.metrics import create_counter

    counter = create_counter("test.counter")

    # Should not raise
    counter.add(1)
    counter.add(5, {"key": "value"})
    counter.add(10, None)


def test_noop_histogram_methods_dont_raise(clean_metrics_env):
    """Test that no-op histogram methods don't raise exceptions."""
    from mellea.telemetry.metrics import create_histogram

    histogram = create_histogram("test.histogram")

    # Should not raise
    histogram.record(100)
    histogram.record(250.5, {"key": "value"})
    histogram.record(500, None)


def test_noop_updown_counter_methods_dont_raise(clean_metrics_env):
    """Test that no-op up-down counter methods don't raise exceptions."""
    from mellea.telemetry.metrics import create_up_down_counter

    counter = create_up_down_counter("test.updown")

    # Should not raise
    counter.add(1)
    counter.add(-1)
    counter.add(5, {"key": "value"})
    counter.add(-3, None)


# Import Safety Tests


def test_graceful_handling_without_opentelemetry(monkeypatch):
    """Test that metrics module handles missing OpenTelemetry gracefully."""
    import mellea.telemetry.metrics as metrics_module

    monkeypatch.setattr(metrics_module, "_OTEL_AVAILABLE", False)
    reset_metrics_state()

    from mellea.telemetry.metrics import create_counter, is_metrics_enabled

    assert not is_metrics_enabled()
    counter = create_counter("test.counter")
    assert counter is not None  # Should be no-op


# Functional Tests with Real Instruments


def test_counter_records_values(enable_metrics):
    """Test that counter actually records values when enabled."""
    from mellea.telemetry.metrics import create_counter

    counter = create_counter("test.functional.counter", unit="1")

    # Add some values
    counter.add(1, {"status": "success"})
    counter.add(2, {"status": "success"})
    counter.add(1, {"status": "error"})

    # Note: We can't easily verify the recorded values without a custom exporter
    # This test mainly ensures no exceptions are raised


def test_histogram_records_values(enable_metrics):
    """Test that histogram actually records values when enabled."""
    from mellea.telemetry.metrics import create_histogram

    histogram = create_histogram("test.functional.latency", unit="ms")

    # Record some values
    histogram.record(100, {"backend": "ollama"})
    histogram.record(250.5, {"backend": "openai"})
    histogram.record(500, {"backend": "ollama"})

    # Note: We can't easily verify the recorded values without a custom exporter
    # This test mainly ensures no exceptions are raised


def test_updown_counter_records_values(enable_metrics):
    """Test that up-down counter actually records values when enabled."""
    from mellea.telemetry.metrics import create_up_down_counter

    counter = create_up_down_counter("test.functional.sessions", unit="1")

    # Add and subtract values
    counter.add(1)  # Session started
    counter.add(1)  # Another session started
    counter.add(-1)  # Session ended

    # Note: We can't easily verify the recorded values without a custom exporter
    # This test mainly ensures no exceptions are raised


# Attribute Tests


def test_counter_with_attributes(enable_metrics):
    """Test counter with various attribute types."""
    from mellea.telemetry.metrics import create_counter

    counter = create_counter("test.attributes.counter")

    # Test with different attribute types
    counter.add(1, {"string": "value", "int": 42, "float": 3.14, "bool": True})
    counter.add(1, {})  # Empty attributes
    counter.add(1, None)  # None attributes


def test_histogram_with_attributes(enable_metrics):
    """Test histogram with various attribute types."""
    from mellea.telemetry.metrics import create_histogram

    histogram = create_histogram("test.attributes.histogram")

    # Test with different attribute types
    histogram.record(100, {"string": "value", "int": 42, "float": 3.14, "bool": True})
    histogram.record(200, {})  # Empty attributes
    histogram.record(300, None)  # None attributes


# Service Name Configuration


def test_custom_service_name(monkeypatch, enable_metrics):
    """Test that custom service name is used."""
    monkeypatch.setenv("OTEL_SERVICE_NAME", "my-custom-service")
    kwargs = _setup_metrics_capturing_provider_kwargs()

    assert kwargs["resource"].attributes["service.name"] == "my-custom-service"


def test_default_service_name(enable_metrics):
    """Test that default service name is 'mellea'."""
    kwargs = _setup_metrics_capturing_provider_kwargs()

    assert kwargs["resource"].attributes["service.name"] == "mellea"


# Console Exporter Tests


def test_console_exporter_enabled(monkeypatch, shutdown_meter_provider):
    """Test that console exporter can be enabled."""
    from opentelemetry.sdk.metrics.export import (
        ConsoleMetricExporter,
        PeriodicExportingMetricReader,
    )

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_CONSOLE", "true")

    with patch(
        "mellea.telemetry.metrics.ConsoleMetricExporter", wraps=ConsoleMetricExporter
    ) as mock_exporter:
        kwargs = _setup_metrics_capturing_provider_kwargs()
        mock_exporter.assert_called_once()

    assert any(
        isinstance(r, PeriodicExportingMetricReader) for r in kwargs["metric_readers"]
    )


def test_console_exporter_disabled_by_default(enable_metrics):
    """Test that console exporter is disabled by default."""
    kwargs = _setup_metrics_capturing_provider_kwargs()

    # No readers attached because no exporter env vars are set in `enable_metrics`.
    assert not kwargs["metric_readers"]


# OTLP Exporter Tests


def test_otlp_explicit_enablement(monkeypatch, shutdown_meter_provider):
    """Test that OTLP exporter requires explicit enablement via MELLEA_METRICS_OTLP."""
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter,
    )

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")

    with patch(
        "mellea.telemetry.metrics.OTLPMetricExporter", wraps=OTLPMetricExporter
    ) as mock_exporter:
        reset_metrics_state()
        mock_exporter.assert_called_once_with(endpoint="http://localhost:4317")


def test_metrics_specific_endpoint_precedence(monkeypatch):
    """Test that OTEL_EXPORTER_OTLP_METRICS_ENDPOINT takes precedence over general endpoint."""
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter,
    )

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://localhost:4318")

    with patch(
        "mellea.telemetry.metrics.OTLPMetricExporter", wraps=OTLPMetricExporter
    ) as mock_exporter:
        reset_metrics_state()
        mock_exporter.assert_called_once_with(endpoint="http://localhost:4318")


def test_custom_export_interval(monkeypatch):
    """Test that custom export interval is configured correctly."""
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_CONSOLE", "true")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "30000")

    with patch(
        "mellea.telemetry.metrics.PeriodicExportingMetricReader",
        wraps=PeriodicExportingMetricReader,
    ) as mock_reader:
        reset_metrics_state()
        assert mock_reader.call_args.kwargs["export_interval_millis"] == 30000


def test_invalid_export_interval_warning(monkeypatch):
    """Test that invalid export interval produces warning and falls back to 60000."""
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_CONSOLE", "true")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "invalid")

    with (
        pytest.warns(UserWarning, match="Invalid OTEL_METRIC_EXPORT_INTERVAL"),
        patch(
            "mellea.telemetry.metrics.PeriodicExportingMetricReader",
            wraps=PeriodicExportingMetricReader,
        ) as mock_reader,
    ):
        reset_metrics_state()
        assert mock_reader.call_args.kwargs["export_interval_millis"] == 60000


def test_otlp_enabled_without_endpoint_warning(monkeypatch):
    """Test that enabling OTLP without endpoint produces helpful warning."""
    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_OTLP", "true")
    # Ensure no endpoint env vars are set (user env could have these)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)

    with pytest.warns(
        UserWarning,
        match="OTLP metrics exporter is enabled.*but no endpoint is configured",
    ):
        reset_metrics_state()


# Prometheus Exporter Tests


def test_prometheus_exporter_enabled(monkeypatch):
    """Test that Prometheus metric reader initializes when enabled."""
    from opentelemetry.exporter.prometheus import PrometheusMetricReader

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_PROMETHEUS", "true")
    kwargs = _setup_metrics_capturing_provider_kwargs()

    assert any(isinstance(r, PrometheusMetricReader) for r in kwargs["metric_readers"])


def test_prometheus_exporter_import_error_warning(monkeypatch):
    """Test that missing Prometheus package produces helpful warning."""
    import sys

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_PROMETHEUS", "true")

    # Temporarily remove the module to simulate ImportError
    original_modules = sys.modules.copy()
    sys.modules["opentelemetry.exporter.prometheus"] = None  # type: ignore

    try:
        with pytest.warns(
            UserWarning,
            match="Prometheus exporter is enabled.*but opentelemetry-exporter-prometheus is not installed",
        ):
            reset_metrics_state()
    finally:
        # Restore modules
        sys.modules.clear()
        sys.modules.update(original_modules)


def test_prometheus_and_otlp_exporters_together(monkeypatch, shutdown_meter_provider):
    """Test that Prometheus and OTLP exporters can run simultaneously."""
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_PROMETHEUS", "true")
    monkeypatch.setenv("MELLEA_METRICS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    kwargs = _setup_metrics_capturing_provider_kwargs()

    reader_types = [type(r) for r in kwargs["metric_readers"]]
    assert PrometheusMetricReader in reader_types
    # OTLP exporter is wrapped in a PeriodicExportingMetricReader
    assert PeriodicExportingMetricReader in reader_types


def test_prometheus_exporter_disabled_by_default(enable_metrics):
    """Test that Prometheus exporter is disabled by default."""
    from opentelemetry.exporter.prometheus import PrometheusMetricReader

    kwargs = _setup_metrics_capturing_provider_kwargs()

    assert not any(
        isinstance(r, PrometheusMetricReader) for r in kwargs["metric_readers"]
    )


def test_prometheus_exporter_with_console_exporter(
    monkeypatch, shutdown_meter_provider
):
    """Test that Prometheus works alongside console exporter."""
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    monkeypatch.setenv("MELLEA_METRICS_ENABLED", "true")
    monkeypatch.setenv("MELLEA_METRICS_PROMETHEUS", "true")
    monkeypatch.setenv("MELLEA_METRICS_CONSOLE", "true")
    kwargs = _setup_metrics_capturing_provider_kwargs()

    reader_types = [type(r) for r in kwargs["metric_readers"]]
    assert PrometheusMetricReader in reader_types
    # Console exporter is wrapped in a PeriodicExportingMetricReader
    assert PeriodicExportingMetricReader in reader_types


# Metric Instrument Tests


def test_metric_instruments_lazy_initialization(enable_metrics):
    """Test that all metric instruments are lazily initialized."""
    from mellea.telemetry.metrics import (
        _adapter_function_invocations_counter,
        _adapter_function_parse_failures_counter,
        _adapter_function_phase_duration_histogram,
        _cost_counter,
        _duration_histogram,
        _requirement_checks_counter,
        _requirement_failures_counter,
        _sampling_attempts_counter,
        _sampling_failures_counter,
        _sampling_successes_counter,
        _time_per_output_chunk_histogram,
        _token_usage_histogram,
        _tool_calls_counter,
        _ttfb_histogram,
    )

    # All initially None
    assert _token_usage_histogram is None
    assert _duration_histogram is None
    assert _ttfb_histogram is None
    assert _time_per_output_chunk_histogram is None
    assert _cost_counter is None
    assert _sampling_attempts_counter is None
    assert _sampling_successes_counter is None
    assert _sampling_failures_counter is None
    assert _requirement_checks_counter is None
    assert _requirement_failures_counter is None
    assert _tool_calls_counter is None
    assert _adapter_function_invocations_counter is None
    assert _adapter_function_phase_duration_histogram is None
    assert _adapter_function_parse_failures_counter is None

    from mellea.telemetry.metrics import (
        record_adapter_function_invocation,
        record_adapter_function_parse_failure,
        record_adapter_function_phase_duration,
        record_cost,
        record_request_duration,
        record_requirement_check,
        record_requirement_failure,
        record_sampling_attempt,
        record_sampling_outcome,
        record_time_per_output_chunk,
        record_token_usage_metrics,
        record_tool_call,
    )

    record_token_usage_metrics(
        input_tokens=100,
        output_tokens=50,
        model="llama2:7b",
        provider="ollama",
        operation="chat",
    )
    record_request_duration(
        duration_s=1.0, model="llama2:7b", provider="ollama", operation="chat"
    )
    record_time_per_output_chunk(
        time_s=0.05, model="llama2:7b", provider="ollama", operation="chat"
    )
    record_cost(cost=0.001, model="llama2:7b", provider="ollama", operation="chat")
    record_sampling_attempt("RejectionSamplingStrategy")
    record_sampling_outcome("RejectionSamplingStrategy", success=True)
    record_sampling_outcome("RejectionSamplingStrategy", success=False)
    record_requirement_check("LLMaJRequirement")
    record_requirement_failure("LLMaJRequirement", "constraint not met")
    record_tool_call("search", "success")
    record_adapter_function_invocation(
        name="answerability",
        revision="r1",
        binding_type="local_file",
        adapter_type="lora",
        outcome="success",
    )
    record_adapter_function_phase_duration("answerability", "prepare", 0.1)
    record_adapter_function_parse_failure("answerability", "r1")

    from mellea.telemetry.metrics import (
        _adapter_function_invocations_counter,
        _adapter_function_parse_failures_counter,
        _adapter_function_phase_duration_histogram,
        _cost_counter,
        _duration_histogram,
        _requirement_checks_counter,
        _requirement_failures_counter,
        _sampling_attempts_counter,
        _sampling_failures_counter,
        _sampling_successes_counter,
        _time_per_output_chunk_histogram,
        _token_usage_histogram,
        _tool_calls_counter,
        _ttfb_histogram,
    )

    assert _token_usage_histogram is not None
    assert _duration_histogram is not None
    assert _time_per_output_chunk_histogram is not None
    assert _adapter_function_invocations_counter is not None
    assert _adapter_function_phase_duration_histogram is not None
    assert _adapter_function_parse_failures_counter is not None
    assert (
        _ttfb_histogram is not None
    )  # initialized together via _get_latency_histograms
    assert _cost_counter is not None
    assert _sampling_attempts_counter is not None
    assert _sampling_successes_counter is not None
    assert _sampling_failures_counter is not None
    assert _requirement_checks_counter is not None
    assert _requirement_failures_counter is not None
    assert _tool_calls_counter is not None


def test_record_metrics_noop_when_disabled(clean_metrics_env):
    """Test that all record functions are no-ops when metrics disabled."""
    from mellea.telemetry.metrics import (
        record_cost,
        record_error,
        record_request_duration,
        record_requirement_check,
        record_requirement_failure,
        record_sampling_attempt,
        record_sampling_outcome,
        record_time_per_output_chunk,
        record_token_usage_metrics,
        record_tool_call,
    )

    record_token_usage_metrics(
        input_tokens=100,
        output_tokens=50,
        model="llama2:7b",
        provider="ollama",
        operation="chat",
    )
    record_request_duration(
        duration_s=1.0, model="llama2:7b", provider="ollama", operation="chat"
    )
    record_time_per_output_chunk(
        time_s=0.05, model="llama2:7b", provider="ollama", operation="chat"
    )
    record_error(
        error_type="timeout",
        model="llama2:7b",
        provider="ollama",
        exception_class="TimeoutError",
        operation="chat",
    )
    record_cost(cost=0.001, model="llama2:7b", provider="ollama", operation="chat")
    record_sampling_attempt("RejectionSamplingStrategy")
    record_sampling_outcome("RejectionSamplingStrategy", success=True)
    record_requirement_check("LLMaJRequirement")
    record_requirement_failure("LLMaJRequirement", "constraint not met")
    record_tool_call("search", "success")

    # No instruments should have been initialized
    from mellea.telemetry.metrics import (
        _cost_counter,
        _duration_histogram,
        _error_counter,
        _requirement_checks_counter,
        _requirement_failures_counter,
        _sampling_attempts_counter,
        _sampling_failures_counter,
        _sampling_successes_counter,
        _time_per_output_chunk_histogram,
        _token_usage_histogram,
        _tool_calls_counter,
        _ttfb_histogram,
    )

    assert _token_usage_histogram is None
    assert _duration_histogram is None
    assert _ttfb_histogram is None
    assert _time_per_output_chunk_histogram is None
    assert _error_counter is None
    assert _cost_counter is None
    assert _sampling_attempts_counter is None
    assert _sampling_successes_counter is None
    assert _sampling_failures_counter is None
    assert _requirement_checks_counter is None
    assert _requirement_failures_counter is None
    assert _tool_calls_counter is None


def test_record_functions_exported_in_public_api():
    """Test that all record functions are exported in the public API."""
    from mellea.telemetry import (
        record_cost,
        record_request_duration,
        record_requirement_check,
        record_requirement_failure,
        record_sampling_attempt,
        record_sampling_outcome,
        record_time_per_output_chunk,
        record_token_usage_metrics,
        record_tool_call,
        record_ttfb,
    )

    assert callable(record_token_usage_metrics)
    assert callable(record_request_duration)
    assert callable(record_ttfb)
    assert callable(record_time_per_output_chunk)
    assert callable(record_cost)
    assert callable(record_sampling_attempt)
    assert callable(record_sampling_outcome)
    assert callable(record_requirement_check)
    assert callable(record_requirement_failure)
    assert callable(record_tool_call)


# Token Counter Tests


def test_record_token_usage_metrics_with_valid_tokens(enable_metrics):
    """Test recording token usage with valid token counts."""
    from mellea.telemetry.metrics import record_token_usage_metrics

    # Should not raise
    record_token_usage_metrics(
        input_tokens=150,
        output_tokens=50,
        model="gpt-4",
        provider="openai",
        operation="chat",
    )


def test_record_token_usage_metrics_with_none_tokens(enable_metrics):
    """Test recording token usage with None values (graceful handling)."""
    from mellea.telemetry.metrics import record_token_usage_metrics

    # Should not raise
    record_token_usage_metrics(
        input_tokens=None,
        output_tokens=None,
        model="llama2:7b",
        provider="ollama",
        operation="chat",
    )


def test_record_token_usage_metrics_with_zero_tokens(enable_metrics):
    """Test recording token usage with zero values (should not record)."""
    from mellea.telemetry.metrics import record_token_usage_metrics

    # Should not raise, but won't record zeros
    record_token_usage_metrics(
        input_tokens=0,
        output_tokens=0,
        model="llama2:7b",
        provider="ollama",
        operation="chat",
    )
