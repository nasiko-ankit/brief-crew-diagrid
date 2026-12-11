"""Nasiko Agent OTel telemetry bootstrap.

Import and call `init_telemetry()` at agent startup to auto-instrument:
- HTTP calls (httpx, requests, urllib3)
- LLM calls (openai, anthropic — via GenAI semantic conventions)
- A2A server spans (incoming requests)

Propagation (traceparent header) is ALWAYS enabled — required for CP flow tracking.
Export to a collector is optional (OTEL_EXPORTER_OTLP_ENDPOINT).
"""

import contextvars
import logging
import os

logger = logging.getLogger(__name__)

_initialized = False
_log_provider = None  # set when logs are exported over OTLP

# ContextVar populated by TraceparentMiddleware for each incoming HTTP request.
# The extracted OTel context (derived from the W3C traceparent header) is stored
# here so that execute(), which runs in a background asyncio Task, can use it
# as the parent when creating the translator.request span.
#
# Using a ContextVar ensures the value is scoped to the asyncio Task that
# handles each request (and any tasks it spawns via asyncio.create_task).
request_otel_context: contextvars.ContextVar = contextvars.ContextVar(
    "nasiko_request_otel_context",
    default=None,
)


def init_telemetry(service_name: str | None = None) -> None:
    """Initialize OpenTelemetry tracing + propagation. Safe to call multiple times."""
    global _initialized
    if _initialized:
        return
    _initialized = True

    try:
        from opentelemetry import metrics, trace
        from opentelemetry.propagate import set_global_textmap
        from opentelemetry.propagators.composite import CompositePropagator
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.trace.propagation.tracecontext import (
            TraceContextTextMapPropagator,
        )
    except ImportError:
        logger.warning("opentelemetry SDK not installed — telemetry disabled")
        return

    name = service_name or os.environ.get("OTEL_SERVICE_NAME", "nasiko-agent")
    resource = Resource.create({"service.name": name})

    # Propagation — ALWAYS enabled (required for flow tracking via traceparent)
    set_global_textmap(CompositePropagator([TraceContextTextMapPropagator()]))

    # TracerProvider — always set so instrumented HTTP clients propagate context
    tracer_provider = TracerProvider(resource=resource)

    # Export — only if endpoint configured
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True))
        )

        metric_reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(endpoint=endpoint, insecure=True),
            export_interval_millis=10000,
        )
        metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[metric_reader]))
        if os.environ.get("OTEL_LOGS_EXPORTER", "otlp").lower() != "none":
            _export_logs(resource, endpoint)

    trace.set_tracer_provider(tracer_provider)

    # Auto-instrument HTTP and LLM clients (propagates traceparent on all outbound calls).
    # NOTE: StarletteInstrumentor is intentionally excluded here — it requires an explicit
    # app instance via instrument_app(app) and does not work reliably via global patching.
    # Context propagation for incoming requests is handled by TraceparentMiddleware instead.
    _auto_instrument()

    logger.info(f"OTel telemetry initialized (export={'enabled → ' + endpoint if endpoint else 'disabled'})")


def _export_logs(resource, endpoint: str) -> None:
    """Send this process's Python logs to the collector, so they reach Loki (the agent's Activity
    tab on Nasiko) and outlive the process: a killed container's last lines stay readable."""
    global _log_provider
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
    except ImportError:
        logger.warning("OTel log export unavailable; logs stay on stdout only")
        return
    provider = LoggerProvider(resource=resource)
    provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(endpoint=endpoint, insecure=True)))
    set_logger_provider(provider)
    logging.getLogger().addHandler(LoggingHandler(level=logging.INFO, logger_provider=provider))
    _log_provider = provider


def flush(timeout_millis: int = 3000) -> None:
    """Push buffered logs out now (before the process is about to exit on purpose)."""
    if _log_provider is not None:
        _log_provider.force_flush(timeout_millis)


def _auto_instrument():
    """Best-effort auto-instrumentation for common libraries."""
    _try_instrument("opentelemetry.instrumentation.httpx", "HTTPXClientInstrumentor")
    _try_instrument("opentelemetry.instrumentation.requests", "RequestsInstrumentor")
    _try_instrument("opentelemetry.instrumentation.logging", "LoggingInstrumentor")
    # LLM clients — GenAI semconv spans (gen_ai.usage.*, gen_ai.request.model,
    # and gen_ai.input/output.messages when content capture is enabled).
    # opentelemetry.instrumentation.openai_v2 is the official OTel package;
    # the un-suffixed openai module is Traceloop's, kept as a fallback.
    _try_instrument("opentelemetry.instrumentation.openai_v2", "OpenAIInstrumentor")
    _try_instrument("opentelemetry.instrumentation.openai", "OpenAIInstrumentor")
    _try_instrument("opentelemetry.instrumentation.anthropic", "AnthropicInstrumentor")


def _try_instrument(module_path: str, class_name: str):
    """Try to instrument a library; skip silently if not installed."""
    try:
        import importlib
        mod = importlib.import_module(module_path)
        instrumentor = getattr(mod, class_name)()
        if not instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.instrument()
    except ImportError:
        logger.debug("%s not installed: not instrumented", module_path)
    except Exception:  # instrumentation is best-effort and must never stop the agent
        logger.warning("could not instrument %s", module_path, exc_info=True)


class TraceparentMiddleware:
    """Raw ASGI middleware that extracts the W3C traceparent header from each incoming
    HTTP request and stores the resulting OTel context in `request_otel_context`.

    This lets execute() — which runs in a background asyncio Task that does not
    have the Starlette request span active — reliably inherit the correct trace
    context for each request, preventing OTel context leakage where all requests
    share the same Tempo trace.

    Using a raw ASGI middleware (rather than BaseHTTPMiddleware) avoids response
    buffering, which matters for the SSE streaming responses used by A2A.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Extract traceparent from ASGI scope headers (bytes).
        headers: dict[str, str] = {}
        for name_b, value_b in scope.get("headers", []):
            # latin-1 decodes every byte, so this cannot fail.
            headers[name_b.decode("latin-1").lower()] = value_b.decode("latin-1")

        try:
            from opentelemetry.propagate import extract as otel_extract
            ctx = otel_extract(headers)
        except Exception:  # a bad header must not fail the request; it just starts a new trace
            logger.warning("could not read the request's trace context", exc_info=True)
            from opentelemetry import context as otel_context
            ctx = otel_context.Context()

        token = request_otel_context.set(ctx)
        try:
            await self.app(scope, receive, send)
        finally:
            request_otel_context.reset(token)
