# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OTLP protocol and endpoint selection (OTEL_EXPORTER_OTLP_PROTOCOL)."""

import importlib.util
import io
import warnings
from unittest.mock import patch

import pytest

from mellea.telemetry._otlp import otlp_endpoint, otlp_protocol

SIGNALS = ("traces", "metrics", "logs")

requires_otel = pytest.mark.skipif(
    importlib.util.find_spec("opentelemetry.exporter.otlp.proto.http") is None,
    reason="OpenTelemetry OTLP exporters not installed",
)


@pytest.fixture(autouse=True)
def clean_otlp_env(monkeypatch):
    """Start every test with no OTLP protocol or endpoint variables set."""
    for prefix in (
        "OTEL_EXPORTER_OTLP",
        *(f"OTEL_EXPORTER_OTLP_{s.upper()}" for s in SIGNALS),
    ):
        monkeypatch.delenv(f"{prefix}_PROTOCOL", raising=False)
        monkeypatch.delenv(f"{prefix}_ENDPOINT", raising=False)


# Protocol resolution


@pytest.mark.parametrize("signal", SIGNALS)
def test_protocol_defaults_to_grpc(signal):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert otlp_protocol(signal) == "grpc"


@pytest.mark.parametrize("signal", SIGNALS)
def test_general_protocol_applies_to_every_signal(monkeypatch, signal):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    assert otlp_protocol(signal) == "http/protobuf"


@pytest.mark.parametrize("signal", SIGNALS)
def test_signal_protocol_wins_over_general(monkeypatch, signal):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_PROTOCOL", "http/protobuf")
    assert otlp_protocol(signal) == "http/protobuf"
    other = next(s for s in SIGNALS if s != signal)
    assert otlp_protocol(other) == "grpc"


def test_protocol_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "HTTP/Protobuf")
    assert otlp_protocol("traces") == "http/protobuf"


def test_empty_signal_protocol_counts_as_unset(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert otlp_protocol("traces") == "http/protobuf"


def test_protocol_whitespace_is_stripped(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", " http/protobuf \n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert otlp_protocol("traces") == "http/protobuf"


def test_blank_signal_protocol_counts_as_unset(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "   ")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert otlp_protocol("traces") == "http/protobuf"


def test_invalid_signal_protocol_warns_and_uses_general(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "udp")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    with pytest.warns(UserWarning, match="OTEL_EXPORTER_OTLP_METRICS_PROTOCOL='udp'"):
        assert otlp_protocol("metrics") == "http/protobuf"


def test_invalid_general_protocol_warns_and_keeps_grpc(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "udp")
    with pytest.warns(UserWarning, match="OTEL_EXPORTER_OTLP_PROTOCOL='udp'"):
        assert otlp_protocol("logs") == "grpc"


def test_http_json_is_not_treated_as_http_protobuf(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json")
    with pytest.warns(UserWarning, match="http/json"):
        assert otlp_protocol("traces") == "grpc"


# Endpoint resolution


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("http://localhost:4318", "http://localhost:4318/v1/{signal}"),
        ("http://localhost:4318/", "http://localhost:4318/v1/{signal}"),
        ("http://localhost:4318/otel", "http://localhost:4318/otel/v1/{signal}"),
        ("http://localhost:4318/otel/", "http://localhost:4318/otel/v1/{signal}"),
    ],
)
def test_http_general_endpoint_gets_signal_path(monkeypatch, signal, base, expected):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", base)
    assert otlp_endpoint(signal, "http/protobuf") == expected.format(signal=signal)


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_signal_endpoint_is_used_as_is(monkeypatch, signal, protocol):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setenv(
        f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "http://localhost:9999/custom"
    )
    assert otlp_endpoint(signal, protocol) == "http://localhost:9999/custom"


@pytest.mark.parametrize("signal", SIGNALS)
def test_grpc_general_endpoint_is_unchanged(monkeypatch, signal):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    assert otlp_endpoint(signal, "grpc") == "http://localhost:4317"


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_no_endpoint_returns_none(protocol):
    assert otlp_endpoint("traces", protocol) is None


# Exporter selection in each signal's setup


@requires_otel
def test_tracing_uses_http_exporter(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    from mellea.telemetry import tracing

    monkeypatch.setenv("MELLEA_TRACES_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")

    with (
        patch(
            "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter",
            wraps=OTLPSpanExporter,
        ) as http_exporter,
        patch("mellea.telemetry.tracing.OTLPSpanExporter") as grpc_exporter,
    ):
        provider = tracing._setup_tracer_provider()
    provider.shutdown()

    http_exporter.assert_called_once_with(endpoint="http://localhost:4318/v1/traces")
    grpc_exporter.assert_not_called()


@requires_otel
def test_metrics_uses_http_exporter(monkeypatch):
    from opentelemetry.sdk.metrics.export import ConsoleMetricExporter

    from mellea.telemetry import metrics

    monkeypatch.setenv("MELLEA_METRICS_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")

    with (
        patch(
            "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
            # Shutdown flushes metrics; keep that flush away from the network.
            return_value=ConsoleMetricExporter(out=io.StringIO()),
        ) as http_exporter,
        patch("mellea.telemetry.metrics.OTLPMetricExporter") as grpc_exporter,
    ):
        provider = metrics._setup_meter_provider()
    provider.shutdown()

    http_exporter.assert_called_once_with(endpoint="http://localhost:4318/v1/metrics")
    grpc_exporter.assert_not_called()


@requires_otel
def test_logging_uses_http_exporter(monkeypatch):
    from mellea.telemetry import logging as mlogging

    if not mlogging._OTEL_AVAILABLE:
        pytest.skip("OpenTelemetry logs SDK not available")

    from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")

    with (
        patch(
            "opentelemetry.exporter.otlp.proto.http.log_exporter.OTLPLogExporter",
            wraps=OTLPLogExporter,
        ) as http_exporter,
        patch("mellea.telemetry.logging.OTLPLogExporter") as grpc_exporter,
    ):
        provider = mlogging._setup_logger_provider()
    provider.shutdown()

    http_exporter.assert_called_once_with(endpoint="http://localhost:4318/v1/logs")
    grpc_exporter.assert_not_called()


@requires_otel
def test_signal_grpc_overrides_general_http(monkeypatch):
    from mellea.telemetry import tracing

    monkeypatch.setenv("MELLEA_TRACES_OTLP", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")

    with (
        patch(
            "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter"
        ) as http_exporter,
        patch(
            "mellea.telemetry.tracing.OTLPSpanExporter", wraps=tracing.OTLPSpanExporter
        ) as grpc_exporter,
    ):
        provider = tracing._setup_tracer_provider()
    provider.shutdown()

    grpc_exporter.assert_called_once_with(endpoint="http://localhost:4317")
    http_exporter.assert_not_called()
