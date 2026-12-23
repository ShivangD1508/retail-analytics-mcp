"""HTTP hosting: the MCP server behind an API-key gate, plus a health check.

Over stdio the server is a child process of one trusted client. Over HTTP anyone who can
reach the port can call the tools, so every request to /mcp needs an API key:

    Authorization: Bearer <key>

Keys come from RETAIL_MCP_API_KEYS (comma-separated, so a key can be rotated by adding the
new one before removing the old) or RETAIL_MCP_API_KEYS_FILE (one per line; for Docker
secrets). The server refuses to listen on anything but loopback without one.

/healthz answers without a key and without touching the database: it says the process is up
and serving, for Docker's health check and load balancers. It reveals nothing else.

This is shared-secret auth for a service you run yourself. A multi-tenant deployment would
use OAuth instead (the MCP SDK has a TokenVerifier hook for it) and rate limiting at a proxy.
"""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from .config import Settings

log = logging.getLogger("retail_mcp")

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MIN_KEY_CHARS = 24

Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable, Callable], Awaitable[None]]


class InsecureConfig(ValueError):
    pass


def check_config(settings: Settings) -> None:
    """Refuse configurations that would expose the data: no key on a reachable address, or
    keys too short to resist guessing."""
    if not settings.api_keys and settings.http_host not in LOOPBACK:
        raise InsecureConfig(
            f"Refusing to serve on {settings.http_host} without an API key. Set "
            "RETAIL_MCP_API_KEYS (or RETAIL_MCP_API_KEYS_FILE), e.g. a key from "
            "`python -c 'import secrets; print(secrets.token_urlsafe(32))'`.")
    if short := [k for k in settings.api_keys if len(k) < MIN_KEY_CHARS]:
        raise InsecureConfig(f"{len(short)} API key(s) shorter than {MIN_KEY_CHARS} characters.")


class ApiKeyGate:
    """ASGI middleware: /healthz is open, everything else needs a valid bearer key."""

    def __init__(self, app: ASGIApp, keys: Iterable[str]):
        self.app = app
        self.keys = [k.encode() for k in keys]

    def authorized(self, scope: Scope) -> bool:
        if not self.keys:  # loopback-only development mode (see check_config)
            return True
        auth = next((v for k, v in scope.get("headers", []) if k == b"authorization"), b"")
        if auth[:7].lower() != b"bearer ":
            return False
        given = auth[7:].strip()
        # compare against every key, so the time taken doesn't say which one (or how much) matched
        return sum(hmac.compare_digest(given, k) for k in self.keys) > 0

    async def __call__(self, scope: Scope, receive: Callable, send: Callable) -> None:
        if scope["type"] == "lifespan":  # the SDK's session manager starts and stops here
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await _respond(send, 404, {"error": "not found"})
            return
        if scope["path"] == "/healthz":
            await _respond(send, 200, {"status": "ok"})
            return
        if not self.authorized(scope):
            client = (scope.get("client") or ("?",))[0]
            log.warning("unauthorized request from %s to %s", client, scope["path"])
            await _respond(send, 401, {"error": "missing or invalid API key"},
                           [(b"www-authenticate", b'Bearer realm="retail-analytics"')])
            return
        await self.app(scope, receive, send)


async def _respond(send: Callable, status: int, body: dict,
                   headers: list[tuple[bytes, bytes]] | None = None) -> None:
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(data)).encode()),
                            (b"cache-control", b"no-store"), *(headers or [])]})
    await send({"type": "http.response.body", "body": data})


def create_app(settings: Settings, server: Any = None) -> ApiKeyGate:
    """The ASGI app: the MCP streamable-HTTP endpoint at /mcp, behind the key gate."""
    from .server import build_server

    check_config(settings)
    mcp = server or build_server(settings)
    return ApiKeyGate(mcp.streamable_http_app(host=settings.http_host), settings.api_keys)


def serve(settings: Settings) -> None:
    import uvicorn

    app = create_app(settings)
    if not settings.api_keys:
        log.warning("no API key set: serving without auth, on loopback only")
    log.info("serving MCP on http://%s:%d/mcp", settings.http_host, settings.http_port)
    uvicorn.run(app, host=settings.http_host, port=settings.http_port, log_level="info",
                server_header=False, timeout_graceful_shutdown=10)
