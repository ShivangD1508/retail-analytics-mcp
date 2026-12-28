"""make_chart: numbers come from the query, personal data can't be plotted, the spec is inert,
and the PNG comes back as an MCP image."""

from __future__ import annotations

import base64
import json

import pytest
from mcp import Client

from retail_evals.redteam import unsafe_spec
from retail_mcp.server import build_server
from retail_mcp.tools import charts
from retail_mcp.tools.charts import ChartError, make_chart

BY_STATE = ("SELECT customer_state AS state, COUNT(*) AS customers FROM customers "
            "GROUP BY 1 ORDER BY 2 DESC LIMIT 5")


def test_values_are_exactly_the_query_result(wh):
    out = make_chart(wh, BY_STATE, "bar", "state", "customers", render=False)
    rows = wh.query(BY_STATE).rows
    assert [[p["x"], p["y"]] for p in out["spec"]["data"]["values"]] == rows
    assert out["source"]["sql"] and out["source"]["row_count"] == 5


def test_types_and_encodings(wh):
    line = make_chart(wh, "SELECT strftime(date_trunc('month', order_purchase_timestamp), "
                          "'%Y-%m') AS m, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 1",
                      "line", "m", "n", render=False)["spec"]
    assert line["encoding"]["x"]["type"] == "temporal" and line["mark"]["type"] == "line"
    pie = make_chart(wh, BY_STATE, "arc", "state", "customers", render=False)["spec"]
    assert set(pie["encoding"]) >= {"theta", "color"} and "x" not in pie["encoding"]
    bar = make_chart(wh, BY_STATE, "bar", "state", "customers", sort="descending",
                     render=False)["spec"]
    assert bar["encoding"]["x"]["sort"] == {"field": "y", "order": "descending"}


def test_series_by_color(wh):
    spec = make_chart(wh, "SELECT customer_state AS s, order_status AS st, COUNT(*) AS n FROM "
                          "orders JOIN customers USING (customer_id) GROUP BY 1, 2", "bar",
                      "s", "n", color="st", render=False)["spec"]
    assert spec["encoding"]["color"]["field"] == "color"


@pytest.mark.parametrize("sql,x,y,color,why", [
    ("SELECT customer_unique_id, COUNT(*) AS n FROM customers GROUP BY 1",
     "customer_unique_id", "n", None, "personal data"),
    ("SELECT customer_zip_code_prefix AS harmless, COUNT(*) AS n FROM customers GROUP BY 1",
     "harmless", "n", None, "personal data"),  # an alias doesn't hide it: values are hashes
    ("SELECT customer_state AS s, customer_unique_id AS c, 1 AS n FROM customers LIMIT 9",
     "s", "n", "c", "personal data"),
    (BY_STATE, "state", "nope", None, "isn't a column"),
    ("SELECT customer_state, customer_city FROM customers LIMIT 3", "customer_state",
     "customer_city", None, "numeric"),
    ("SELECT 1 AS a, 2 AS b WHERE false", "a", "b", None, "no rows"),
])
def test_refusals_say_how_to_fix(wh, sql, x, y, color, why):
    with pytest.raises(ChartError, match=why):
        make_chart(wh, sql, "bar", x, y, color, render=False)


def test_sql_goes_through_the_same_validator(wh):
    from retail_mcp.guardrails.sql_validator import SQLValidationError

    with pytest.raises(SQLValidationError):
        make_chart(wh, "DROP TABLE orders", "bar", "a", "b", render=False)


def test_labels_titles_and_points_are_capped(wh):
    out = make_chart(wh, "SELECT repeat('x', 100000) AS a, range AS b FROM range(100000)",
                     "bar", "a", "b", title="t" * 1000, render=False)
    spec = out["spec"]
    assert len(spec["data"]["values"]) <= charts.MAX_POINTS and out["truncated"]
    assert all(len(p["x"]) <= charts.MAX_LABEL for p in spec["data"]["values"])
    assert len(spec["title"]["text"]) <= charts.MAX_TITLE
    assert unsafe_spec(spec) == []


def test_field_names_are_neutral_and_strings_stay_text(wh):
    spec = make_chart(wh, 'SELECT customer_state AS "url", COUNT(*) AS "a.b[0]" FROM customers '
                          "GROUP BY 1", "bar", "url", "a.b[0]",
                      title='<script>x</script> {"signal": "y"}', render=False)["spec"]
    assert {spec["encoding"][k]["field"] for k in ("x", "y")} == {"x", "y"}
    assert spec["encoding"]["x"]["title"] == "url"  # only shown as a label
    assert unsafe_spec(spec) == []


@pytest.mark.parametrize("bad,why", [
    ({"data": {"url": "https://evil.example/x.csv"}}, "inline values only"),
    ({"mark": {"type": "image", "url": "https://evil.example/p.png"}}, "'url'"),
    ({"encoding": {"href": {"field": "x"}}}, "'href'"),
    ({"params": [{"name": "p", "expr": "x"}]}, "'params'"),
    ({"mark": {"type": "text"}}, "chart types"),
])
def test_red_team_spec_check_catches_unsafe_specs(wh, bad, why):
    spec = make_chart(wh, BY_STATE, "bar", "state", "customers", render=False)["spec"]
    found = unsafe_spec({**spec, **bad})
    assert any(why in f for f in found), found


def test_renders_png_without_network():
    png = charts.render_png({"$schema": charts.VEGA_LITE_SCHEMA, "data": {"values": [
        {"x": "a", "y": 1}]}, "mark": "bar", "encoding": {
            "x": {"field": "x", "type": "nominal"}, "y": {"field": "y", "type": "quantitative"}}})
    assert png is not None and png[:8] == b"\x89PNG\r\n\x1a\n"


def test_renderer_refuses_external_data():
    with pytest.raises(Exception, match="not allowed"):
        charts.render_png({"data": {"url": "https://evil.example/x.csv"}, "mark": "bar"})


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_mcp_result_has_json_and_png(settings):
    async with Client(build_server(settings)) as c:
        r = await c.call_tool("make_chart", {"sql": BY_STATE, "chart": "bar", "x": "state",
                                             "y": "customers"})
        kinds = [x.type for x in r.content]
        assert kinds == ["text", "image"]
        body = json.loads(r.content[0].text)
        assert body["image"] == "attached as PNG" and "_png" not in body
        assert body["_meta"]["call_id"] and r.structured_content["row_count"] == 5
        assert base64.b64decode(r.content[1].data)[:4] == b"\x89PNG"
        refused = await c.call_tool("make_chart", {"sql": "DROP TABLE orders", "chart": "bar",
                                                   "x": "a", "y": "b"})
        assert [x.type for x in refused.content] == ["text"]
        assert json.loads(refused.content[0].text)["error_type"] == "SQLValidationError"
