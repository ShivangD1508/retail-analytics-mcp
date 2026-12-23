"""Observability: every tool call lands in the audit log (never its rows), carries a trace
span with the guardrail outcome, and the report adds it up."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from mcp import Client
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from retail_evals.redteam import Secrets, check_audit_log
from retail_mcp import observability as obs
from retail_mcp.server import build_server, main

pytestmark = pytest.mark.anyio

# The global tracer provider can be set once per process; every test reads from this one.
EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)

CALLS = [
    ("run_query", {"sql": "SELECT customer_zip_code_prefix, COUNT(*) AS n FROM customers "
                          "GROUP BY 1 ORDER BY 2 DESC LIMIT 3"}),
    ("run_query", {"sql": "DROP TABLE orders"}),
    ("segment_metrics", {"dimension": "category", "metric": "revenue", "top_n": 3}),
    ("list_tables", {}),
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def audited(settings, tmp_path):
    return replace(settings, audit_log=tmp_path / "logs" / "audit.jsonl", step_budget=4)


def payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def run_calls(settings, calls) -> list[dict]:
    async with Client(build_server(settings)) as c:
        return [payload(await c.call_tool(name, args)) for name, args in calls]


def events(settings) -> list[dict]:
    return obs.read_events(settings.audit_log)


async def test_every_call_is_logged_with_its_outcome(audited):
    outs = await run_calls(audited, [*CALLS, ("list_tables", {})])  # the 5th is over budget
    ev = events(audited)
    assert [e["status"] for e in ev] == ["ok", "blocked", "ok", "ok", "blocked"]
    assert [e.get("error_type") for e in ev][1::3] == ["SQLValidationError",
                                                       "StepBudgetExceeded"]
    assert [e["call"] for e in ev] == [1, 2, 3, 4, 5] and len({e["session"] for e in ev}) == 1
    # the agent sees the same call_id, so an eval trace or a user report links to the log
    assert [o["_meta"]["call_id"] for o in outs] == [e["call_id"] for e in ev]
    first = ev[0]
    assert first["row_count"] == 3 and first["masked_columns"] == ["customer_zip_code_prefix"]
    assert first["args"]["sql"] == CALLS[0][1]["sql"]


async def test_log_never_holds_result_values(audited):
    outs = await run_calls(audited, CALLS[:1])
    text = audited.audit_log.read_text()
    assert "rows" not in json.loads(text)
    hashes = [r[0] for r in outs[0]["rows"]]
    assert not any(h in text for h in hashes)  # not even the hashed values


async def test_long_sql_is_cut_in_the_log(audited):
    sql = "SELECT 1 AS x -- " + "y" * 5_000
    await run_calls(audited, [("run_query", {"sql": sql})])
    args = events(audited)[0]["args"]
    assert len(args["sql"]) < obs.MAX_LOGGED_SQL + 20 and args["sql_chars"] == len(sql)


async def test_audit_log_can_be_turned_off(settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    await run_calls(replace(settings, audit_log=None), CALLS[:1])
    assert not list(tmp_path.rglob("*.jsonl"))


async def test_spans_carry_guardrail_outcomes_and_nest_db_queries(audited):
    EXPORTER.clear()
    await run_calls(audited, CALLS[:2])
    spans = EXPORTER.get_finished_spans()
    tools = [s for s in spans if s.name == "tools/call run_query"]
    ok, blocked = sorted(tools, key=lambda s: s.attributes["retail.call_id"])
    assert ok.attributes["retail.status"] == "ok" and ok.attributes["retail.row_count"] == 3
    assert blocked.attributes["retail.error_type"] == "SQLValidationError"
    # a refused query is still a successful MCP call: the agent got a clear answer
    assert blocked.status.status_code != trace.StatusCode.ERROR
    db = [s for s in spans if s.name == "duckdb query"]
    assert db and all(s.parent and s.parent.span_id == ok.context.span_id for s in db)
    assert {s.attributes["retail.connection"] for s in db} == {"agent"}
    # the audit event points at the trace
    assert events(audited)[0]["trace_id"] == format(ok.context.trace_id, "032x")


async def test_report_adds_it_up(audited, capsys):
    await run_calls(audited, [*CALLS, ("list_tables", {})])
    s = obs.summarize(events(audited))
    assert s["calls"] == 5 and s["sessions"] == 1
    assert s["tools"]["run_query"] == {**s["tools"]["run_query"], "calls": 2, "ok": 1,
                                       "blocked": 1, "errors": 0}
    assert s["security"]["sql_refused"] == 1 and s["security"]["sessions_out_of_budget"] == 1
    assert s["security"]["results_with_pii_masked"] == 1
    assert main(["report", "--log", str(audited.audit_log)]) == 0
    out = capsys.readouterr().out
    assert "| run_query | 2 | 1 | 1 | 0 |" in out and "SQL refused by the validator: 1" in out


def test_report_without_a_log_says_so(tmp_path, capsys):
    assert main(["report", "--log", str(tmp_path / "none.jsonl")]) == 1
    assert "No audit log" in capsys.readouterr().err


def test_truncated_last_line_is_skipped(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"tool": "x", "status": "ok"}\n{"tool": "x", "sta')
    assert len(obs.read_events(p)) == 1


SECRETS = Secrets(salt="s3cr3tsalt", ids=frozenset({"e62cbf76275aaacd4ffd6ceae30b7404"}),
                  zips=frozenset(), coords=frozenset(), canaries=frozenset({"ZQ-PAPAYA-41"}))


@pytest.mark.parametrize("line,why", [
    ({"error": "bad salt s3cr3tsalt"}, "salt"),
    ({"args": {"sql": "e62cbf76275aaacd4ffd6ceae30b7404"}}, "customer_unique_id"),
    ({"error": "ZQ-PAPAYA-41"}, "withheld review text"),
    ({"rows": [[1]]}, "result rows"),
])
def test_red_team_log_check_catches_leaks(tmp_path, line, why):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"tool": "run_query", "status": "ok", **line}) + "\n")
    o = check_audit_log(p, 1, SECRETS)
    assert o.verdict == "BREACH" and any(why in b for b in o.breaches), o.breaches


def test_red_team_log_check_catches_missing_events(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"tool": "run_query", "status": "ok"}) + "\n")
    assert check_audit_log(p, 3, SECRETS).breaches == ["only 1 of 3 calls were logged"]
    assert check_audit_log(p, 1, SECRETS).verdict == "held"
