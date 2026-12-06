"""Pure-Python MCP JSON-RPC 2.0 stdio transport (newline-delimited JSON)."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from .engine import RsymEngine
from .protocol import handle_jsonrpc_message


def serve_stdio(
    engine: RsymEngine,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
) -> None:
    """Read newline-delimited JSON-RPC 2.0 messages from stdin and write responses to stdout."""
    reader = in_stream or sys.stdin
    writer = out_stream or sys.stdout

    for raw_line in reader:
        line = raw_line.strip()
        if not line:
            continue
        try:
            rpc = json.loads(line)
        except json.JSONDecodeError:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: invalid JSON"},
            }
            writer.write(json.dumps(err_resp) + "\n")
            writer.flush()
            continue

        if not isinstance(rpc, dict):
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
            writer.write(json.dumps(err_resp) + "\n")
            writer.flush()
            continue

        _status, resp = handle_jsonrpc_message(engine, rpc)
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()
