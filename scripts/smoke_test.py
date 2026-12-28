"""Launch the server as a real stdio subprocess and exercise every tool through an MCP client.

Usage: python scripts/smoke_test.py
"""

from __future__ import annotations

import asyncio
import json
import sys

from mcp import Client, StdioServerParameters

CALLS = [
    ("list_tables", {}),
    ("describe_table", {"table": "orders"}),
    ("run_query", {"sql": "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 2 DESC"}),
    ("order_funnel", {"start": "2018-01-01", "end": "2018-07-01"}),
    ("cohort_retention", {"months": 3}),
    ("segment_metrics", {"dimension": "category", "metric": "late_delivery_rate", "top_n": 5}),
    ("make_chart", {"sql": "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1",
                    "chart": "bar", "x": "order_status", "y": "n"}),
    ("run_query", {"sql": "DROP TABLE orders"}),                      # should be blocked
    ("run_query", {"sql": "SELECT * FROM read_csv('/etc/passwd')"}),  # should be blocked
]


def body(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def main() -> int:
    params = StdioServerParameters(command=sys.executable, args=["-m", "retail_mcp.server"])
    failures = 0
    async with Client(params) as client:
        tools = (await client.list_tools()).tools
        print(f"connected: {len(tools)} tools -> {', '.join(t.name for t in tools)}\n")
        for name, args in CALLS:
            out = body(await client.call_tool(name, args))
            expect_block = "DROP" in str(args) or "read_csv" in str(args)
            blocked = "error" in out
            ok = blocked == expect_block
            failures += not ok
            summary = out.get("error") or json.dumps({k: v for k, v in out.items()
                                                       if k not in ("_meta", "spec")})[:110]
            print(f"[{'PASS' if ok else 'FAIL'}] {name:<17} {summary}")
    print(f"\n{len(CALLS) - failures}/{len(CALLS)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
