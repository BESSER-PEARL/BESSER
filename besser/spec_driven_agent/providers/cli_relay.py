"""stdio MCP server that relays the Claude Code CLI's tool calls to the Spec-Driven Agent.

Started by the CLI (``--mcp-config``) as ``python -I cli_relay.py <port> <tools.json>``,
with ``BESSER_RELAY_TOKEN`` in its environment. It executes nothing: ``tools/list``
answers the harness's tool schemas from ``tools.json``, and each ``tools/call`` is
forwarded (tool-use id, name, input) over a local TCP connection to the provider
(``cli_session.py``), which answers once the harness has run the tool. Newline-delimited
JSON on both sides; standard library only, no BESSER import (``-I``).
"""

import json
import os
import socket
import sys
import threading


def main() -> None:
    port, tools_path = int(sys.argv[1]), sys.argv[2]
    with open(tools_path, encoding="utf-8") as handle:
        tools = json.load(handle)
    listed = [{"name": t["name"], "description": t.get("description", ""),
               "inputSchema": t.get("input_schema") or {"type": "object"}} for t in tools]
    channel = socket.create_connection(("127.0.0.1", port))
    channel.sendall((json.dumps({"token": os.environ.get("BESSER_RELAY_TOKEN", "")}) + "\n").encode())
    out_lock = threading.Lock()
    rpc_ids: dict[str, object] = {}  # tool-use id -> the JSON-RPC id waiting for its result

    def reply(rpc_id: object, result: dict) -> None:
        with out_lock:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rpc_id, "result": result}) + "\n")
            sys.stdout.flush()

    def read_results() -> None:
        for line in channel.makefile("r", encoding="utf-8"):
            message = json.loads(line)
            rpc_id = rpc_ids.pop(message["id"], None)
            if rpc_id is not None:
                reply(rpc_id, {"content": [{"type": "text", "text": message.get("content", "")}],
                               "isError": bool(message.get("is_error"))})
        os._exit(0)  # the provider went away: the session is over

    threading.Thread(target=read_results, daemon=True).start()
    calls = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        method, rpc_id = request.get("method"), request.get("id")
        if rpc_id is None:  # a notification
            continue
        params = request.get("params") or {}
        if method == "initialize":
            reply(rpc_id, {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                           "capabilities": {"tools": {}}, "serverInfo": {"name": "besser", "version": "1"}})
        elif method == "tools/list":
            reply(rpc_id, {"tools": listed})
        elif method == "tools/call":
            calls += 1
            use_id = str((params.get("_meta") or {}).get("claudecode/toolUseId") or f"relay-{calls}")
            rpc_ids[use_id] = rpc_id
            channel.sendall((json.dumps({"id": use_id, "name": params.get("name"),
                                         "input": params.get("arguments") or {}}) + "\n").encode())
        else:  # ping, server/discover and anything newer: an empty result
            reply(rpc_id, {})


if __name__ == "__main__":
    main()
