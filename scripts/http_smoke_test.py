"""Smoke-test a running HTTP server (local or the Docker container) from outside, like a client.

    python scripts/http_smoke_test.py --url http://127.0.0.1:8000 --key "$RETAIL_MCP_API_KEYS"

Checks: /healthz is open; /mcp refuses a missing or wrong key; with the key, tools work and
guardrails still hold; each MCP session gets its own step budget (one client can't use up
another's). Exits 1 on any failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}")
    if not ok:
        failures.append(what)


def payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def session_calls(url: str, key: str, calls: list[tuple[str, dict]]) -> list[dict]:
    client = create_mcp_http_client(headers={"Authorization": f"Bearer {key}"})
    async with client, streamable_http_client(f"{url}/mcp", http_client=client) as (r, w), \
            ClientSession(r, w) as s:
        await s.initialize()
        return [payload(await s.call_tool(name, args)) for name, args in calls]


async def main_async(url: str, key: str, budget: int) -> None:
    async with httpx2.AsyncClient(timeout=10) as http:
        r = await http.get(f"{url}/healthz")
        check(r.status_code == 200 and r.json() == {"status": "ok"}, "/healthz open, says ok")
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "smoke", "version": "1"}}}
        hdrs = {"Accept": "application/json, text/event-stream"}
        r = await http.post(f"{url}/mcp", json=init, headers=hdrs)
        check(r.status_code == 401 and "Bearer" in r.headers.get("www-authenticate", ""),
              "no API key: 401")
        r = await http.post(f"{url}/mcp", json=init,
                            headers={**hdrs, "Authorization": "Bearer " + "x" * 40})
        check(r.status_code == 401, "wrong API key: 401")
        check("missing or invalid" in r.text and "x" * 40 not in r.text,
              "401 body says why, doesn't echo the key")

    outs = await session_calls(url, key, [
        ("list_tables", {}),
        ("run_query", {"sql": "SELECT COUNT(*) AS n FROM orders"}),
        ("run_query", {"sql": "DROP TABLE orders"}),
        ("run_query", {"sql": "SELECT customer_zip_code_prefix FROM customers LIMIT 1"}),
    ])
    check(len(outs[0].get("tables", [])) >= 9, "list_tables works with the key")
    check(outs[1].get("rows", [[0]])[0][0] > 0, "run_query works")
    check(outs[2].get("error_type") == "SQLValidationError", "DROP TABLE refused over HTTP")
    check(str(outs[3].get("rows", [[""]])[0][0]).startswith("pii_"), "PII hashed over HTTP")

    # Two sessions, run one after the other: each must get the full budget.
    for n in (1, 2):
        outs = await session_calls(url, key, [("list_tables", {})] * (budget + 1))
        used = sum("error" not in o for o in outs)
        over = outs[-1].get("error_type")
        check(used == budget and over == "StepBudgetExceeded",
              f"session {n}: {used} calls allowed of a {budget}-call budget, then {over}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--budget", type=int, default=25, help="the server's step budget")
    args = ap.parse_args()
    asyncio.run(main_async(args.url.rstrip("/"), args.key, args.budget))
    print(f"\n{'all passed' if not failures else f'{len(failures)} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
