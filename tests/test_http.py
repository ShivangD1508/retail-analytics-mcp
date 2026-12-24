"""HTTP hosting: the API-key gate, refusing unsafe configs, per-session step budgets, and an
end-to-end run of scripts/http_smoke_test.py against a real `retail-mcp --http` process."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from retail_mcp import config
from retail_mcp.guardrails.limits import SessionBudgets, StepBudgetExceeded
from retail_mcp.http_app import ApiKeyGate, InsecureConfig, check_config
from retail_mcp.server import main

ROOT = Path(__file__).resolve().parents[1]
KEY = "k" * 32
OTHER = "o" * 32


# --------------------------------------------------------------------------- the gate

async def _inner(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inner"})


def call(gate: ApiKeyGate, path: str = "/mcp", auth: str | None = None,
         kind: str = "http") -> tuple[int, dict, bytes]:
    headers = [(b"authorization", auth.encode())] if auth is not None else []
    scope = {"type": kind, "path": path, "headers": headers, "client": ("10.0.0.9", 5)}
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(msg):
        sent.append(msg)

    asyncio.run(gate(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), body


@pytest.fixture
def gate():
    return ApiKeyGate(_inner, [KEY, OTHER])


def test_health_is_open_and_says_nothing_else(gate):
    status, _, body = call(gate, "/healthz")
    assert status == 200 and body == b'{"status": "ok"}'


@pytest.mark.parametrize("auth", [None, "", "Bearer", f"Basic {KEY}", "Bearer wrong",
                                  f"Bearer {KEY[:-1]}", f"Bearer {KEY}x"])
def test_mcp_needs_a_valid_key(gate, auth):
    status, headers, body = call(gate, "/mcp", auth)
    assert status == 401 and headers[b"www-authenticate"].startswith(b"Bearer")
    assert KEY.encode() not in body


@pytest.mark.parametrize("auth", [f"Bearer {KEY}", f"bearer {KEY}", f"Bearer {OTHER}"])
def test_any_configured_key_passes(gate, auth):  # several keys: rotate without downtime
    assert call(gate, "/mcp", auth)[2] == b"inner"


def test_every_path_but_health_is_gated(gate):
    assert call(gate, "/anything")[0] == 401


def test_lifespan_passes_through_and_websockets_are_refused():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    g = ApiKeyGate(inner, [KEY])
    asyncio.run(g({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]
    assert call(g, "/mcp", f"Bearer {KEY}", kind="websocket")[0] == 404


def test_without_keys_the_gate_is_open_for_loopback_dev():
    assert call(ApiKeyGate(_inner, []), "/mcp")[2] == b"inner"


# --------------------------------------------------------------------------- config

def test_refuses_a_reachable_address_without_a_key(settings):
    with pytest.raises(InsecureConfig, match="without an API key"):
        check_config(replace(settings, http_host="0.0.0.0", api_keys=frozenset()))
    check_config(replace(settings, http_host="127.0.0.1", api_keys=frozenset()))
    check_config(replace(settings, http_host="0.0.0.0", api_keys=frozenset({KEY})))


def test_refuses_short_keys(settings):
    with pytest.raises(InsecureConfig, match="shorter"):
        check_config(replace(settings, api_keys=frozenset({"short"})))


def test_main_exits_instead_of_serving_unprotected(monkeypatch, db_path):
    monkeypatch.setenv("RETAIL_MCP_DB", str(db_path))
    monkeypatch.delenv("RETAIL_MCP_API_KEYS", raising=False)
    assert main(["--http", "--host", "0.0.0.0", "--port", "1"]) == 2


def test_keys_and_salt_can_come_from_files(tmp_path, monkeypatch):
    (tmp_path / "keys").write_text(f"{KEY}\n\n{OTHER}\n")
    (tmp_path / "salt").write_text("abc123\n")
    monkeypatch.setenv("RETAIL_MCP_API_KEYS", "")
    monkeypatch.setenv("RETAIL_MCP_API_KEYS_FILE", str(tmp_path / "keys"))
    monkeypatch.delenv("RETAIL_MCP_PII_SALT", raising=False)
    monkeypatch.setenv("RETAIL_MCP_PII_SALT_FILE", str(tmp_path / "salt"))
    s = config.Settings()
    assert s.api_keys == {KEY, OTHER} and s.pii_salt == "abc123"
    assert KEY not in repr(s) and "abc123" not in repr(s)


# --------------------------------------------------------------------------- budgets

def test_each_session_has_its_own_budget():
    b = SessionBudgets(2)
    b.get("a").spend("t"), b.get("a").spend("t")
    with pytest.raises(StepBudgetExceeded):
        b.get("a").spend("t")
    assert b.get("b").spend("t") == 1  # a's loop doesn't stop b


def test_session_budgets_are_bounded():
    b = SessionBudgets(5, max_sessions=3)
    for s in "abcd":
        b.get(s).spend("t")
    assert len(b) == 3


# --------------------------------------------------------------------------- end to end

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_http_server_end_to_end(db_path, tmp_path):
    """The real CLI, over real HTTP: the smoke test the Docker job runs, on a local process."""
    port = _free_port()
    env = {**os.environ, "RETAIL_MCP_DB": str(db_path), "RETAIL_MCP_API_KEYS": KEY,
           "RETAIL_MCP_STEP_BUDGET": "4", "RETAIL_MCP_AUDIT_LOG": str(tmp_path / "a.jsonl")}
    server = subprocess.Popen([sys.executable, "-m", "retail_mcp.server", "--http",
                               "--port", str(port)], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        r = subprocess.run([sys.executable, ROOT / "scripts/http_smoke_test.py", "--url",
                            f"http://127.0.0.1:{port}", "--key", KEY, "--budget", "4"],
                           capture_output=True, text=True, timeout=120, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "FAIL" not in r.stdout
    finally:
        server.terminate()
        _, err = server.communicate(timeout=10)
    assert KEY not in err.decode() and KEY not in (tmp_path / "a.jsonl").read_text()
    assert '"client": "key-' in (tmp_path / "a.jsonl").read_text()
