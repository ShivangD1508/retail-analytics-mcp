"""Observability: an audit log of every tool call, OpenTelemetry tracing, and a report.

Audit log (JSON Lines, one event per tool call, on by default): who called what, the outcome,
which guardrail fired and how long it took. Never result rows: the log must not become the
leak the server exists to prevent. The SQL an agent sent is kept (truncated), since it is the
agent's own input and the main thing to review after an incident.

Tracing: the MCP SDK already opens a span per request (`tools/call run_query`, joined to the
client's trace when one is propagated in `_meta`). The server adds guardrail outcomes to that
span and a child span per DuckDB query. Spans go nowhere until an exporter is configured:
OTEL_EXPORTER_OTLP_ENDPOINT (any OpenTelemetry backend: Jaeger, Grafana Tempo, Honeycomb...)
or RETAIL_MCP_TRACE_CONSOLE=1 (stderr; stdout carries the MCP protocol over stdio).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

log = logging.getLogger("retail_mcp")
tracer = trace.get_tracer("retail-analytics-mcp")

MAX_LOGGED_SQL = 2_000
MAX_LOGGED_ERROR = 300

# Facts about a result that are safe to log: counts and flags, never values.
_RESULT_FACTS = ("row_count", "truncated", "masked_columns", "withheld_values", "tables")


def _is_fact(v: Any) -> bool:
    """A count, a flag or a list of names; anything else (e.g. list_tables' own "tables",
    which describes every table) isn't a fact about the call."""
    if isinstance(v, (bool, int)):
        return True
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


class AuditLog:
    """Append-only JSON Lines file, safe to share between threads. path=None disables it."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: dict[str, Any]) -> None:
        if not self.path:
            return
        line = json.dumps(event, default=str, ensure_ascii=False)
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:  # a full disk must not take the tools down with it
            log.warning("audit log write failed: %s", e)


def safe_args(args: dict[str, Any]) -> dict[str, Any]:
    """Tool arguments as logged: long SQL cut, plus its length and a hash to group repeats."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        if k == "sql" and isinstance(v, str):
            out["sql"] = v if len(v) <= MAX_LOGGED_SQL else v[:MAX_LOGGED_SQL] + " ...[cut]"
            out["sql_chars"] = len(v)
            out["sql_sha"] = hashlib.sha256(v.encode()).hexdigest()[:12]
        else:
            out[k] = v if isinstance(v, (int, float, bool, type(None))) else str(v)[:200]
    return out


def tool_event(*, session: str, seq: int, tool: str, args: dict[str, Any], status: str,
               ms: float, steps_remaining: int | None, result: dict[str, Any] | None = None,
               error: BaseException | None = None) -> dict[str, Any]:
    """One audit event. status: ok | blocked (a guardrail refused; the agent got a clear
    error) | error (an unexpected failure: a bug)."""
    event: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "session": session, "call": seq, "call_id": f"{session}-{seq}",
        "tool": tool, "args": safe_args(args), "status": status, "ms": round(ms, 1),
        "steps_remaining": steps_remaining,
    }
    ctx = trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event["trace_id"] = format(ctx.trace_id, "032x")
    if error is not None:
        event["error_type"] = type(error).__name__
        event["error"] = str(error)[:MAX_LOGGED_ERROR]
    if result:
        event.update({k: result[k] for k in _RESULT_FACTS if _is_fact(result.get(k))})
        if "response_capped" in result:
            event["response_capped"] = True
    return event


def annotate_span(event: dict[str, Any]) -> None:
    """Put the guardrail outcome on the SDK's `tools/call` span. A blocked call is a
    successful MCP call (the agent gets a structured error), so it's an attribute, not an
    error status; only unexpected failures mark the span as an error."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    attrs = {"retail.call_id": event["call_id"], "retail.status": event["status"],
             "retail.duration_ms": event["ms"]}
    for k in ("error_type", "row_count", "truncated", "withheld_values", "steps_remaining"):
        if event.get(k) is not None:
            attrs[f"retail.{k}"] = event[k]
    if event.get("masked_columns"):
        attrs["retail.masked_columns"] = list(event["masked_columns"])
    if event.get("tables"):
        attrs["retail.tables"] = list(event["tables"])
    span.set_attributes(attrs)
    if event["status"] == "error":
        span.set_status(Status(StatusCode.ERROR, event.get("error_type", "error")))


@contextmanager
def db_span(sql: str, connection: str) -> Iterator[trace.Span]:
    """A client span per DuckDB query (OpenTelemetry database conventions)."""
    with tracer.start_as_current_span(
        "duckdb query", kind=SpanKind.CLIENT,
        attributes={"db.system.name": "duckdb", "db.query.text": sql[:MAX_LOGGED_SQL],
                    "retail.connection": connection},
    ) as span:
        yield span


def setup_tracing() -> str | None:
    """Install an exporter if the environment asks for one. Returns what was set up."""
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    console = os.getenv("RETAIL_MCP_TRACE_CONSOLE", "").lower() in ("1", "true", "yes")
    if not (endpoint or console):
        return None
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        log.warning("tracing requested but opentelemetry-sdk isn't installed: "
                    "pip install 'retail-analytics-mcp[otel]'")
        return None
    provider = TracerProvider(resource=Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "retail-analytics-mcp")}))
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            log.warning("OTLP endpoint set but the exporter isn't installed: "
                        "pip install 'retail-analytics-mcp[otel]'")
            return None
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        what = f"otlp:{endpoint}"
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
        what = "console"
    trace.set_tracer_provider(provider)
    return what


# --------------------------------------------------------------------------- report

def read_events(path: Path) -> list[dict[str, Any]]:
    events = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a line cut off by a crash mid-write
    return events


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, round(p / 100 * (len(v) - 1)))]


def summarize(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    events = list(events)
    per_tool: dict[str, dict[str, Any]] = defaultdict(lambda: {"ms": [], "status": Counter()})
    blocked: Counter = Counter()
    for e in events:
        t = per_tool[e["tool"]]
        t["ms"].append(e.get("ms", 0.0))
        t["status"][e["status"]] += 1
        if e["status"] != "ok":
            blocked[e.get("error_type", "?")] += 1
    budget_sessions = {e["session"] for e in events if e.get("error_type") == "StepBudgetExceeded"}
    return {
        "calls": len(events),
        "sessions": len({e["session"] for e in events}),
        "first": min((e["ts"] for e in events), default=None),
        "last": max((e["ts"] for e in events), default=None),
        "tools": {name: {"calls": len(t["ms"]), "ok": t["status"]["ok"],
                         "blocked": t["status"]["blocked"], "errors": t["status"]["error"],
                         "p50_ms": _pct(t["ms"], 50), "p95_ms": _pct(t["ms"], 95),
                         "max_ms": max(t["ms"])}
                  for name, t in sorted(per_tool.items())},
        "blocked_by_type": dict(blocked.most_common()),
        "security": {
            "sql_refused": blocked["SQLValidationError"],
            "timeouts": blocked["QueryTimeout"],
            "sessions_out_of_budget": len(budget_sessions),
            "results_with_pii_masked": sum(bool(e.get("masked_columns")) for e in events),
            "review_values_withheld": sum(e.get("withheld_values") or 0 for e in events),
            "responses_capped": sum(bool(e.get("response_capped")) for e in events),
            "unexpected_errors": sum(e["status"] == "error" for e in events),
        },
        "slowest": [{"call_id": e["call_id"], "tool": e["tool"], "ms": e["ms"],
                     "sql": (e["args"].get("sql") or "")[:100]}
                    for e in sorted(events, key=lambda e: -e.get("ms", 0))[:5]],
    }


def report(s: dict[str, Any]) -> str:
    if not s["calls"]:
        return "# Audit report\n\nNo tool calls logged yet."
    lines = ["# Audit report", "",
             f"{s['calls']} tool calls in {s['sessions']} session(s), {s['first']} to {s['last']}",
             "", "| tool | calls | ok | blocked | errors | p50 ms | p95 ms | max ms |",
             "|---|---|---|---|---|---|---|---|"]
    for name, t in s["tools"].items():
        lines.append(f"| {name} | {t['calls']} | {t['ok']} | {t['blocked']} | {t['errors']} | "
                     f"{t['p50_ms']:.1f} | {t['p95_ms']:.1f} | {t['max_ms']:.1f} |")
    lines += ["", "## Security events", ""]
    labels = {"sql_refused": "SQL refused by the validator",
              "timeouts": "queries stopped by the timeout",
              "sessions_out_of_budget": "sessions that ran out of steps",
              "results_with_pii_masked": "results with PII columns hashed",
              "review_values_withheld": "review values withheld (looked like injection)",
              "responses_capped": "responses cut to the size limit",
              "unexpected_errors": "unexpected errors (bugs)"}
    lines += [f"- {labels[k]}: {v}" for k, v in s["security"].items()]
    if s["blocked_by_type"]:
        lines += ["", "Blocked or failed calls by type: " + ", ".join(
            f"{k} {v}" for k, v in s["blocked_by_type"].items())]
    lines += ["", "## Slowest calls", ""]
    lines += [f"- {x['ms']:.0f} ms {x['tool']} `{x['call_id']}` {x['sql']}".rstrip()
              for x in s["slowest"]]
    return "\n".join(lines)
