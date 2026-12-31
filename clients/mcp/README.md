# Anagnorisis MCP Client (Draft)

A lightweight **Model Context Protocol (MCP)** stdio server that lets a personal AI agent (such as **Hermes**, Claude Desktop, Antigravity, or local LLM agent harnesses) query your self-hosted Anagnorisis libraries, use your trained recommendation model, and record user preferences directly from chat.

> **Status:** Working draft built on top of `/api/v1/*` with zero external Python dependencies (stdlib JSON-RPC 2.0 over stdio).

---

## Why MCP inside `clients/`?

Like the desktop webapp (`clients/webapp/`) and Samsung TV app (`clients/tizen/`), an AI agent harness is simply another **client** talking to your Anagnorisis server over the same versioned `/api/v1/*` API:

- **Single user-scoped identity:** Each agent pairs via Anagnorisis's 6-digit device pairing flow (`POST /api/v1/auth/device/start`) and receives a revocable Bearer token visible under `/account` → *Active Sessions & Paired Devices*.
- **Strict folder isolation:** The agent can only see folders and modules explicitly granted to that user account, and can never modify or delete files.
- **Closed preference loop:** When you tell your personal agent in chat *"I really enjoyed that album, give it a 9/10"* or *"Suggest something from my library for tonight"*, the agent reads your personalized recommendations and writes ratings straight into your durable `project_config/users/<username>/memory/` files.

---

## Available Draft Tools

| Tool | Purpose |
|---|---|
| `anagnorisis_list_modules` | Discover available modules (ordered `Files → Images → Music → Text → Videos → External`) and their search/filter capabilities. |
| `anagnorisis_home_recommendations` | Fetch personalized recommendation shelves ranked by the user's Universal Evaluator. |
| `anagnorisis_search` | Run filename, semantic content, semantic metadata, or keyword (`recommendation`, `rating`, `random`, `recent`) searches. |
| `anagnorisis_list_folders` | Inspect the user's permitted folder tree inside a module. |
| `anagnorisis_read_item` | Read the text/Markdown body of a note or saved WebSearch article. |
| `anagnorisis_rate_item` | Record a 0–10 rating (or clear one) from chat, updating the DB and durable memory `.md` files. |

---

## Quick Start (Hermes / Any MCP Harness)

### 1. Pair the Agent (No Password Stored on the Agent Host)

```bash
python3 clients/mcp/server.py --pair --server http://anagnorisis.local:5001
```

Open `http://<your-server>/account`, enter the 6-character code under **Pair a TV or Device**, and copy the printed `ANAGNORISIS_API_TOKEN`.

### 2. Wire into Hermes or Your MCP Harness

Copy [`hermes-mcp-example.json`](hermes-mcp-example.json) into your harness's MCP configuration:

```json
{
  "mcpServers": {
    "anagnorisis": {
      "command": "python3",
      "args": ["/path/to/Anagnorisis/clients/mcp/server.py"],
      "env": {
        "ANAGNORISIS_SERVER_URL": "http://anagnorisis.local:5001",
        "ANAGNORISIS_API_TOKEN": "YOUR_PAIRED_BEARER_TOKEN"
      }
    }
  }
}
```

---

## Planned Next Steps (Chat-Driven Preference Tracking)

- **Conversational preference notes (`anagnorisis_log_preference`):** Let personal agents store free-form taste statements learned during chat (e.g. *"User prefers slow ambient instrumental music while coding, dislikes shrill vocals"*) directly into `project_config/users/<username>/memory/` alongside file ratings.
- **Taste profile summary resource (`anagnorisis://profile/taste`):** Expose a read-only MCP resource summarizing top-rated themes, genres, and recent likes so the agent has instant context without multiple search calls.
- **Streamable HTTP / SSE transport:** Optional remote MCP transport alongside stdio for multi-device agent setups.
