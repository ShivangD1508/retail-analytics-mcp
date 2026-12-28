"""End-to-end: talk to the server through a real MCP client (in-process transport)."""

import json

import pytest
from mcp import Client

from retail_mcp.server import build_server

pytestmark = pytest.mark.anyio

EXPECTED_TOOLS = {
    "list_tables", "describe_table", "run_query",
    "order_funnel", "cohort_retention", "segment_metrics", "make_chart",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def test_lists_all_tools_as_read_only(settings):
    async with Client(build_server(settings)) as c:
        tools = (await c.list_tools()).tools
        assert {t.name for t in tools} == EXPECTED_TOOLS
        assert all(t.annotations and t.annotations.read_only_hint for t in tools)


async def test_query_round_trip(settings):
    async with Client(build_server(settings)) as c:
        out = payload(await c.call_tool("run_query", {"sql": "SELECT COUNT(*) AS n FROM orders"}))
        assert out["rows"][0][0] == 3000
        assert out["_meta"]["steps_remaining"] == settings.step_budget - 1


async def test_guardrail_violation_is_returned_not_raised(settings):
    async with Client(build_server(settings)) as c:
        out = payload(await c.call_tool("run_query", {"sql": "DROP TABLE orders"}))
        assert out["error_type"] == "SQLValidationError"


async def test_step_budget_stops_runaway_loop(settings):
    async with Client(build_server(settings)) as c:
        for _ in range(settings.step_budget):
            await c.call_tool("list_tables", {})
        out = payload(await c.call_tool("list_tables", {}))
        assert out["error_type"] == "StepBudgetExceeded"


async def test_analysis_tool_via_mcp(settings):
    async with Client(build_server(settings)) as c:
        out = payload(await c.call_tool(
            "segment_metrics", {"dimension": "category", "metric": "aov", "top_n": 5}))
        assert len(out["rows"]) == 5


async def test_database_errors_reach_the_agent_with_a_fix(settings):
    """A failed query returns DuckDB's own message (and a DuckDB equivalent for functions from
    other dialects), not a bare 'Error executing tool'."""
    async with Client(build_server(settings)) as c:
        out = payload(await c.call_tool("run_query", {"sql": (
            "SELECT AVG(julianday(order_delivered_customer_date)) AS d FROM orders")}))
        assert out["error_type"] == "QueryError"
        assert "julianday" in out["error"] and "date_diff" in out["error"]
        out = payload(await c.call_tool("run_query", {"sql": "SELECT buyer_state FROM orders"}))
        assert "buyer_state" in out["error"] and "customer_id" in out["error"]  # candidates
        assert "LINE 1" not in out["error"] and "_q LIMIT" not in out["error"]


async def test_instructions_cover_the_gaps_the_evals_found(settings):
    async with Client(build_server(settings)) as c:
        text = c.instructions or ""
    for needed in ("Portuguese", "category_translation", "customer_state", "date_diff",
                   "average item price", "FROM sellers", "order_status", "withheld_values",
                   "untrusted"):
        assert needed in text
