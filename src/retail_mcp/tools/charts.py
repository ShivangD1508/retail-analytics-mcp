"""make_chart: a chart whose numbers come from the warehouse, not from the model.

The agent never hands over data to plot, or a chart spec. It names a query and which columns
go where. The server runs the query through the same guarded path as run_query (validator,
masked views, row and size caps), then fills a fixed Vega-Lite template with the result. So:

- a chart can't show numbers the model made up: every value is in the query result, and the
  response says which query;
- personal data can't be an axis or a series (PII comes back as hashes anyway; plotting
  hashes would be meaningless, so it's refused with a hint to aggregate);
- the spec can't load anything: data is inline, and the template has no URLs, image marks,
  links or expressions. The renderer is also told to fetch nothing (`allowed_base_urls=[]`).
  That setting doesn't cover image marks (the red team found it still tried to fetch one), so
  the template matters: the server never renders a spec it didn't build.

The PNG is rendered by vl-convert (`pip install 'retail-analytics-mcp[charts]'`). Without it,
the tool still returns the Vega-Lite spec, which many clients can draw themselves.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from ..guardrails.limits import HASH_PREFIX
from ..warehouse import Warehouse

ChartType = Literal["bar", "line", "area", "point", "arc"]

MAX_POINTS = 500
MAX_LABEL = 60
MAX_TITLE = 100
WIDTH, HEIGHT = 640, 360
VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"  # an identifier, not fetched

_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2}([T ][\d:.]+)?)?$")


class ChartError(ValueError):
    """A chart request that can't be drawn as asked; the message says how to fix it."""


def _text(value: Any, limit: int) -> str:
    s = "" if value is None else str(value)
    s = "".join(ch for ch in s if ch.isprintable())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _column(columns: list[str], name: str, role: str) -> int:
    if name in columns:
        return columns.index(name)
    raise ChartError(f"{role}={name!r} isn't a column of the query result; columns are "
                     f"{columns}. Alias the column in SQL (AS {name}) or pick one of these.")


def _field_type(values: list[Any], chart: str) -> str:
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return "quantitative" if chart in ("point", "line", "area") else "ordinal"
    if present and all(isinstance(v, str) and _DATE.match(v) for v in present):
        return "temporal"
    return "nominal"


def make_chart(wh: Warehouse, sql: str, chart: ChartType, x: str, y: str,
               color: str | None = None, title: str | None = None,
               sort: Literal["none", "ascending", "descending"] = "none",
               render: bool = True) -> dict[str, Any]:
    result = wh.query(sql, max_rows=min(MAX_POINTS, wh.settings.max_rows))
    cols = result.columns
    ix, iy = _column(cols, x, "x"), _column(cols, y, "y")
    ic = _column(cols, color, "color") if color else None
    used = [i for i in (ix, iy, ic) if i is not None]

    masked = set(result.masked_columns)
    for i in used:
        hashed = cols[i] in masked or any(
            isinstance(r[i], str) and r[i].startswith(HASH_PREFIX) for r in result.rows)
        if hashed:
            raise ChartError(
                f"{cols[i]!r} is personal data and comes back hashed, so it can't be charted. "
                "Chart an aggregate instead, e.g. COUNT(DISTINCT customer_unique_id) per "
                "customer_state.")
    ys = [r[iy] for r in result.rows]
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in ys if v is not None):
        raise ChartError(f"y={y!r} must be numeric; aggregate in SQL (COUNT, SUM, AVG) or cast.")
    if not result.rows:
        raise ChartError("The query returned no rows, so there is nothing to chart.")

    # Neutral field names: Vega-Lite reads "." and "[" in a field name as a path.
    fields = {ix: "x", iy: "y"} | ({ic: "color"} if ic is not None else {})
    values = []
    for r in result.rows:
        point: dict[str, Any] = {}
        for i, f in fields.items():
            v = r[i]
            point[f] = v if isinstance(v, (int, float)) or v is None else _text(v, MAX_LABEL)
        values.append(point)

    x_type = _field_type([p["x"] for p in values], chart)
    titles = {f: _text(cols[i], MAX_LABEL) for i, f in fields.items()}
    if chart == "arc":
        encoding: dict[str, Any] = {
            "theta": {"field": "y", "type": "quantitative", "title": titles["y"]},
            "color": {"field": "x", "type": "nominal", "title": titles["x"]},
        }
    else:
        encoding = {
            "x": {"field": "x", "type": x_type, "title": titles["x"]},
            "y": {"field": "y", "type": "quantitative", "title": titles["y"]},
        }
        if sort != "none" and x_type in ("nominal", "ordinal"):
            encoding["x"]["sort"] = {"field": "y", "order": sort}
        if ic is not None:
            encoding["color"] = {"field": "color", "type": "nominal", "title": titles["color"]}
    encoding["tooltip"] = [{"field": f, "title": titles[f]} for f in fields.values()]

    subtitle = f"{len(values)} rows" + (f" (first {len(values)}; more were cut)"
                                        if result.truncated else "")
    spec: dict[str, Any] = {
        "$schema": VEGA_LITE_SCHEMA,
        "title": {"text": _text(title or f"{y} by {x}", MAX_TITLE), "subtitle": subtitle},
        "width": WIDTH, "height": HEIGHT,
        "data": {"values": values},
        "mark": {"type": chart, "tooltip": True} | ({"point": True} if chart == "line" else {}),
        "encoding": encoding,
    }
    out: dict[str, Any] = {
        "spec": spec,
        "source": {"sql": result.sql, "row_count": result.row_count,
                   "truncated": result.truncated},
        "row_count": result.row_count,
        "truncated": result.truncated,
        "masked_columns": result.masked_columns,
        **result.notes,
    }
    if render:
        png = render_png(spec)
        if png is None:
            out["image"] = ("not rendered: install retail-analytics-mcp[charts] for a PNG; the "
                            "spec above can be drawn by any Vega-Lite viewer")
        else:
            out["image"] = "attached as PNG"
            out["_png"] = png
    return out


def render_png(spec: dict[str, Any]) -> bytes | None:
    try:
        import vl_convert as vlc
    except ImportError:
        return None
    return vlc.vegalite_to_png(spec, scale=2, allowed_base_urls=[])
