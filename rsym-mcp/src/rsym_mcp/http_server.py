"""Hardened zero-dependency Streamable HTTP MCP JSON-RPC 2.0 server (POST /mcp + GET /health)."""

from __future__ import annotations

import dataclasses
import hmac
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .engine import RsymEngine
from .protocol import SERVER_NAME, SERVER_VERSION, handle_jsonrpc_message


@dataclasses.dataclass
class RsymHttpServerHandle:
    server: ThreadingHTTPServer
    thread: threading.Thread
    host: str
    port: int
    url: str

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)


def _constant_time_token_match(provided: str, expected: str) -> bool:
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def start_rsym_http_server(
    engine: RsymEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 3847,
    auth_token: str | None = None,
    max_body_bytes: int = 1024 * 1024,
    allowed_origins: list[str] | None = None,
) -> RsymHttpServerHandle:
    """
    Start a background ThreadingHTTPServer exposing:
      - GET  /health (storage integrity & status)
      - POST /mcp    (MCP JSON-RPC 2.0 Streamable HTTP)

    Binds strictly to 127.0.0.1 by default, supports optional timing-safe Bearer auth
    via `auth_token` or `RSYM_HTTP_TOKEN`, caps request bodies at 1 MiB (HTTP 413),
    and emits CORS headers only for explicitly allowlisted origins.
    """
    effective_token = auth_token if auth_token is not None else os.environ.get("RSYM_HTTP_TOKEN", "")
    effective_max_bytes = max(4096, int(max_body_bytes))
    origin_allowlist = set(allowed_origins or [])

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout/stderr clean during MCP operation and tests
            return

        def _cors_headers(self) -> dict[str, str]:
            origin = self.headers.get("Origin")
            if origin and origin in origin_allowlist:
                return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
            return {}

        def _send_json(
            self,
            status_code: int,
            body: Any,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization, mcp-session-id")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            try:
                url_path = self.path.split("?", 1)[0]
                if url_path == "/health":
                    reports = engine.check_integrity()
                    healthy = all(r.ok for r in reports)
                    self._send_json(
                        200 if healthy else 503,
                        {
                            "status": "ok" if healthy else "degraded",
                            "server": SERVER_NAME,
                            "version": SERVER_VERSION,
                            "transport": "streamable-http",
                            "integrity": [dataclasses.asdict(r) for r in reports],
                        },
                    )
                    return
                if url_path == "/mcp":
                    self._send_json(
                        405,
                        {"error": "Method Not Allowed. Streamable HTTP MCP requests use POST /mcp."},
                        {"Allow": "POST, OPTIONS"},
                    )
                    return
                self._send_json(404, {"error": "Not Found. Use POST /mcp or GET /health."})
            except Exception as exc:
                self._send_json(
                    500,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(exc)}},
                )

        def do_POST(self) -> None:  # noqa: N802
            try:
                url_path = self.path.split("?", 1)[0]
                if url_path != "/mcp":
                    self._send_json(404, {"error": "Not Found. Use POST /mcp or GET /health."})
                    return

                if effective_token:
                    auth_header = self.headers.get("Authorization", "")
                    bearer = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
                    if not bearer or not _constant_time_token_match(bearer, effective_token):
                        self._send_json(
                            401,
                            {"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized"}},
                        )
                        return

                content_len_raw = self.headers.get("Content-Length")
                if content_len_raw is None:
                    self._send_json(
                        411,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Content-Length required"}},
                    )
                    return
                try:
                    content_len = int(content_len_raw)
                except ValueError:
                    self._send_json(
                        400,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}},
                    )
                    return

                if content_len < 0 or content_len > effective_max_bytes:
                    # Drain a bounded prefix so small over-limit payloads don't trigger TCP RST before client reads 413
                    if 0 < content_len <= 65536:
                        try:
                            self.rfile.read(content_len)
                        except OSError:
                            pass
                    self.close_connection = True
                    self._send_json(
                        413,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32013, "message": "Payload too large"}},
                        {"Connection": "close"},
                    )
                    return

                raw_body = self.rfile.read(content_len).decode("utf-8")
                try:
                    rpc = json.loads(raw_body)
                except json.JSONDecodeError:
                    self._send_json(
                        400,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: invalid JSON"}},
                    )
                    return

                if not isinstance(rpc, dict):
                    self._send_json(
                        400,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"}},
                    )
                    return

                session_id = (self.headers.get("Mcp-Session-Id") or "").strip() or str(uuid.uuid4())
                status_code, resp = handle_jsonrpc_message(engine, rpc)
                if resp is None:
                    self.send_response(status_code)
                    for k, v in self._cors_headers().items():
                        self.send_header(k, v)
                    self.send_header("Mcp-Session-Id", session_id)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                self._send_json(status_code, resp, {"Mcp-Session-Id": session_id})
            except Exception as exc:
                self._send_json(
                    500,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(exc)}},
                )

    server = ThreadingHTTPServer((host, port), _Handler)
    bound_host, bound_port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, name="rsym-http-server", daemon=True)
    thread.start()
    return RsymHttpServerHandle(
        server=server,
        thread=thread,
        host=str(bound_host),
        port=int(bound_port),
        url=f"http://{bound_host}:{bound_port}/mcp",
    )
