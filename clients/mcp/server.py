#!/usr/bin/env python3
"""Anagnorisis MCP Server (Draft) — Model Context Protocol bridge for personal AI agents.

Connects agent harnesses (such as Hermes, Claude Desktop, Antigravity, or local
LLM runners) to your self-hosted Anagnorisis server over ``/api/v1/*`` using a
revocable user-scoped Bearer token.

Zero external dependencies: speaks MCP JSON-RPC 2.0 over stdio using Python's
standard library so it can be launched directly with ``python3 server.py``.

Environment variables:
  ANAGNORISIS_SERVER_URL  Base URL of your server (default: http://localhost:5001)
  ANAGNORISIS_API_TOKEN   Bearer token obtained via ``python3 server.py --pair``
                          or ``POST /api/v1/auth/login``

Quick pairing helper (no password needed on the agent host):
  python3 clients/mcp/server.py --pair --server http://anagnorisis.local:5001
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "anagnorisis-mcp"
SERVER_VERSION = "0.1.0-draft"
DEFAULT_SERVER_URL = "http://localhost:5001"


class AnagnorisisClient:
    """Thin stdlib HTTP client for ``/api/v1/*`` using Bearer authentication."""

    def __init__(self, server_url: str, token: str = "", timeout: float = 30.0):
        self.server_url = (server_url or DEFAULT_SERVER_URL).strip().rstrip("/")
        self.token = (token or "").strip()
        self.timeout = timeout

    def request(self, method: str, path: str, *, params: dict | None = None,
                body: dict | None = None, auth: bool = True) -> dict[str, Any]:
        url = self.server_url + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None and v != ""}
            if clean:
                url += ("&" if "?" in url else "?") + urllib.parse.urlencode(clean)

        headers = {"Accept": "application/json"}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {"ok": True}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
                msg = payload.get("error") or raw or f"HTTP {exc.code}"
            except Exception:
                msg = raw or f"HTTP {exc.code}"
            raise RuntimeError(f"Anagnorisis API error ({exc.code}): {msg}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Anagnorisis server at {self.server_url}: {exc.reason}") from exc


# ── MCP Tool Definitions ──────────────────────────────────────────────────────

TOOLS: list[dict[str, Any]] = [
    {
        "name": "anagnorisis_list_modules",
        "description": (
            "List all Anagnorisis library modules available to the signed-in user "
            "(ordered: Files, Images, Music, Text, Videos, then external modules) "
            "along with their supported search modes, filter options, and keywords."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "anagnorisis_home_recommendations",
        "description": (
            "Fetch personalized recommendation shelves across the user's libraries "
            "ranked by their trained personal preference model. Use this when the user "
            "asks what to watch, listen to, read, or explore based on their taste."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Items per shelf (4-20, default 8).",
                    "minimum": 4,
                    "maximum": 20,
                    "default": 8,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "anagnorisis_search",
        "description": (
            "Search or rank items inside an Anagnorisis module using filename matching, "
            "multimodal semantic content search, semantic metadata search, or special "
            "ranking keywords ('recommendation', 'rating', 'random', 'recent', 'file_size')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "module": {
                    "type": "string",
                    "description": "Module name (e.g. 'files', 'images', 'music', 'text', 'videos', 'YouTube', 'WebSearch').",
                    "default": "files",
                },
                "query": {
                    "type": "string",
                    "description": "Search phrase, file path (for Find Similar), or keyword ('recommendation', 'rating', 'random', 'recent').",
                    "default": "",
                },
                "mode": {
                    "type": "string",
                    "enum": ["file-name", "semantic-content", "semantic-metadata"],
                    "description": "Search mode (default: 'semantic-metadata').",
                    "default": "semantic-metadata",
                },
                "path": {
                    "type": "string",
                    "description": "Optional folder VFS path to restrict search scope.",
                    "default": "",
                },
                "media_type": {
                    "type": "string",
                    "enum": ["all", "images", "audio", "videos", "text", "documents", "other"],
                    "description": "Optional media-type filter when module is 'files'.",
                    "default": "all",
                },
                "order": {
                    "type": "string",
                    "enum": ["most-relevant", "least-relevant"],
                    "default": "most-relevant",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling variety (0 = deterministic, 0.2 = slight variety, 1-2 = exploratory).",
                    "minimum": 0,
                    "maximum": 5,
                    "default": 0,
                },
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 60, "default": 12},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "anagnorisis_list_folders",
        "description": "Inspect the user's permitted folder tree inside a module.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "module": {"type": "string", "default": "files"},
                "path": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "anagnorisis_read_item",
        "description": "Read the text or Markdown content of a text note or saved WebSearch page.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Exact file_path returned by anagnorisis_search or anagnorisis_home_recommendations.",
                },
                "module": {
                    "type": "string",
                    "description": "Module owning the item (e.g. 'text', 'files', 'WebSearch').",
                    "default": "text",
                },
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "anagnorisis_rate_item",
        "description": (
            "Record the user's personal preference rating (0 to 10) for an item in "
            "Anagnorisis. Updates both the database and the user's durable memory "
            "files so future personal model training and recommendations reflect "
            "preferences expressed during chat."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Exact file_path of the item to rate.",
                },
                "rating": {
                    "type": ["number", "null"],
                    "description": "Rating from 0 to 10 (or null to clear an existing rating).",
                    "minimum": 0,
                    "maximum": 10,
                },
            },
            "required": ["file_path", "rating"],
            "additionalProperties": False,
        },
    },
]


def _compact_item(item: dict[str, Any]) -> dict[str, Any]:
    """Return an LLM-friendly projection of an API v1 item."""
    out = {
        "module": item.get("module"),
        "title": item.get("title") or item.get("base_name"),
        "file_path": item.get("file_path"),
        "media_type": item.get("media_type"),
        "subtitle": item.get("subtitle"),
        "user_rating": item.get("user_rating"),
        "model_rating": item.get("model_rating"),
        "search_score": item.get("search_score"),
    }
    if item.get("url"):
        out["url"] = item["url"]
    if item.get("preview_text"):
        out["preview_text"] = str(item["preview_text"])[:320]
    return {k: v for k, v in out.items() if v is not None and v != ""}


def dispatch_tool(client: AnagnorisisClient, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one MCP tool against ``/api/v1/*`` and return a structured payload."""
    if not client.token:
        raise RuntimeError(
            "ANAGNORISIS_API_TOKEN is not set. Run "
            "'python3 clients/mcp/server.py --pair --server <url>' to pair this agent."
        )

    if name == "anagnorisis_list_modules":
        res = client.request("GET", "/api/v1/modules", params={"client": "tv"})
        mods = [
            {
                "name": m.get("name"),
                "title": m.get("title"),
                "category": m.get("category"),
                "ready": m.get("ready"),
                "search_modes": m.get("search_modes"),
                "keywords": m.get("keywords"),
                "media_types": m.get("media_types"),
            }
            for m in (res.get("modules") or [])
        ]
        return {"ok": True, "ready": res.get("ready"), "modules": mods}

    if name == "anagnorisis_home_recommendations":
        limit = int(args.get("limit", 8))
        res = client.request("GET", "/api/v1/home", params={"limit": limit})
        shelves = [
            {
                "module": s.get("module"),
                "title": s.get("title"),
                "total_files": s.get("total_files"),
                "items": [_compact_item(i) for i in (s.get("items") or [])],
            }
            for s in (res.get("shelves") or [])
        ]
        return {"ok": True, "shelves": shelves}

    if name == "anagnorisis_search":
        module = str(args.get("module") or "files")
        params = {
            "path": args.get("path", ""),
            "text_query": args.get("query", ""),
            "mode": args.get("mode", "semantic-metadata"),
            "order": args.get("order", "most-relevant"),
            "temperature": args.get("temperature", 0),
            "page": args.get("page", 1),
            "limit": args.get("limit", 12),
            "media_type": args.get("media_type", "all"),
        }
        res = client.request("GET", f"/api/v1/modules/{urllib.parse.quote(module, safe='')}/files", params=params)
        return {
            "ok": True,
            "module": module,
            "total_files": res.get("total_files", 0),
            "page": res.get("page", 1),
            "total_pages": res.get("total_pages", 1),
            "items": [_compact_item(i) for i in (res.get("items") or [])],
        }

    if name == "anagnorisis_list_folders":
        module = str(args.get("module") or "files")
        res = client.request(
            "GET",
            f"/api/v1/modules/{urllib.parse.quote(module, safe='')}/folders",
            params={"path": args.get("path", "")},
        )
        return {"ok": True, "module": module, "folders": res.get("folders")}

    if name == "anagnorisis_read_item":
        file_path = str(args.get("file_path") or "").strip()
        if not file_path:
            raise RuntimeError("'file_path' is required.")
        module = str(args.get("module") or "text")
        return client.request(
            "GET",
            "/api/v1/media/content",
            params={"path": file_path, "module": module},
        )

    if name == "anagnorisis_rate_item":
        file_path = str(args.get("file_path") or "").strip()
        if not file_path:
            raise RuntimeError("'file_path' is required.")
        rating = args.get("rating", None)
        return client.request(
            "POST",
            "/api/v1/media/rate",
            body={"file_path": file_path, "rating": rating},
        )

    raise RuntimeError(f"Unknown tool: {name}")


# ── MCP JSON-RPC 2.0 Stdio Loop ───────────────────────────────────────────────

def handle_jsonrpc_message(client: AnagnorisisClient, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return the response (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications (no id) expect no response
    if msg_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            payload = dispatch_tool(client, tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server(client: AnagnorisisClient) -> None:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            resp = handle_jsonrpc_message(client, msg)

        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def run_interactive_pairing(server_url: str, device_name: str) -> int:
    """Use Anagnorisis's 6-character device pairing flow to mint a revocable Bearer token."""
    client = AnagnorisisClient(server_url)
    ping = client.request("GET", "/api/v1/ping", auth=False)
    if not ping.get("has_users"):
        print(f"Server at {client.server_url} has no users yet. Complete /setup first.", file=sys.stderr)
        return 1

    started = client.request(
        "POST",
        "/api/v1/auth/device/start",
        body={"device_name": device_name},
        auth=False,
    )
    user_code = started["user_code"]
    device_code = started["device_code"]
    poll_interval = max(2, int(started.get("poll_interval", 3)))

    print(f"\n  Anagnorisis Agent Pairing Code:  {user_code}")
    print(f"  Approve at: {client.server_url}/account  (under 'Pair a TV or Device')")
    print("  Waiting for approval...\n", flush=True)

    while True:
        time.sleep(poll_interval)
        poll = client.request(
            "POST",
            "/api/v1/auth/device/poll",
            body={"device_code": device_code},
            auth=False,
        )
        if poll.get("status") == "approved":
            user = poll.get("user") or {}
            print(f"Paired as {user.get('username')} ({user.get('role')})!\n")
            print("Add these environment variables to your Hermes / MCP harness config:")
            print(f"  ANAGNORISIS_SERVER_URL={client.server_url}")
            print(f"  ANAGNORISIS_API_TOKEN={poll['token']}")
            return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anagnorisis MCP Server (Draft)")
    parser.add_argument(
        "--server",
        default=os.environ.get("ANAGNORISIS_SERVER_URL", DEFAULT_SERVER_URL),
        help=f"Anagnorisis server URL (default: {DEFAULT_SERVER_URL})",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("ANAGNORISIS_API_TOKEN", ""),
        help="Bearer API token (or set ANAGNORISIS_API_TOKEN)",
    )
    parser.add_argument(
        "--pair",
        action="store_true",
        help="Run the 6-digit device pairing flow to obtain a revocable Bearer token.",
    )
    parser.add_argument(
        "--device-name",
        default="Personal AI Agent (MCP)",
        help="Device label shown in Anagnorisis /account Active Sessions.",
    )
    args = parser.parse_args(argv)

    if args.pair:
        return run_interactive_pairing(args.server, args.device_name)

    client = AnagnorisisClient(args.server, args.token)
    run_stdio_server(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
