"""Minimal stdio MCP server for the test suite — stdlib only.

Just enough JSON-RPC for the sidecar's MCP client: initialize handshake,
tools/list, tools/call. Echoes the client's protocolVersion back (the SDK
rejects mismatches). Line iteration is safe here: raw CR cannot appear
inside a JSON string on the wire.

Calls are served concurrently, like a real server: a cancelled slow call
(``block``) must not hold up the ones behind it.
"""

import json
import sys
import threading
import time

TOOLS = [
    {
        "name": "add",
        "description": "Add two integers.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "fail",
        "description": "Always fails.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "block",
        "description": "Sleep for the given seconds, then return.",
        "inputSchema": {
            "type": "object",
            "properties": {"seconds": {"type": "number"}},
            "required": ["seconds"],
        },
    },
]


def handle(msg: dict) -> dict | None:
    method = msg.get("method")
    if method == "initialize":
        return {
            "protocolVersion": msg["params"]["protocolVersion"],
            "capabilities": {},
            "serverInfo": {"name": "test-mcp", "version": "1.0"},
        }
    if method and method.startswith("notifications/"):
        return None  # notification (initialized, cancelled, …) — no id, no response
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = msg["params"]["name"]
        args = msg["params"].get("arguments") or {}
        if name == "add":
            return {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}
        if name == "fail":
            return {"content": [{"type": "text", "text": "boom"}], "isError": True}
        if name == "block":
            time.sleep(args["seconds"])
            return {"content": [{"type": "text", "text": f"slept {args['seconds']:g}"}]}
    raise ValueError(f"unknown method: {method}")


def answer(msg: dict, write: threading.Lock) -> None:
    result = handle(msg)
    if result is None or msg.get("id") is None:
        return
    with write:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
        sys.stdout.flush()


def main() -> None:
    write = threading.Lock()
    for line in sys.stdin:
        if line.strip():
            threading.Thread(target=answer, args=(json.loads(line), write), daemon=True).start()


if __name__ == "__main__":
    main()
