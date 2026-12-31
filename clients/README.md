# Anagnorisis Clients

Anagnorisis separates the **server + ML/search engine** (`app.py`, `src/`, `anagnorisis_core/`, `modules/`) from **front-end and agent clients** (`clients/`). Modules no longer ship HTML, CSS, or JavaScript — each module exposes a declarative structural UI schema (`modules/<name>/ui_schema.py` via `GET /api/v1/modules`), and every client builds its interface automatically from that schema.

All clients follow the same authoritative module ordering:
**`Files` → `Images` → `Music` → `Text` → `Videos` → External modules** (plus `Train` on desktop web).

All clients share the unified application icon generated from `project_info/logos/v0.2.jpeg`.

| Client | Target Platform | Status | Description |
|---|---|---|---|
| [`webapp/`](webapp/README.md) | Desktop / Mobile Web Browser | Active (built-in) | Full-featured schema-driven desktop web UI (editing, Task Manager, Admin, Remote Servers, Training), served at `/`. |
| [`tv-web/`](tv-web/README.md) | Any Browser (`/tv/`) & TV Core | Active (built-in) | 10-foot YouTube-TV-style interface with D-pad spatial navigation, 6-digit pairing, and full-screen players. |
| [`tizen/`](tizen/README.md) | Samsung Smart TV (Tizen OS 5.5+) | Active (`.wgt`) | Samsung TV wrapper around `tv-web/` with remote key bindings and AVPlay fallback. |
| [`mcp/`](mcp/README.md) | Personal AI Agents (Hermes, Claude, Antigravity) | Draft (runnable) | Zero-dependency MCP stdio server exposing Anagnorisis search, personal recommendations, and chat-driven rating/preference tracking over `/api/v1/*`. |
| [`ios/`](ios/README.md) | iOS / iPadOS (SwiftUI) | Placeholder | Planned native iOS app consuming `/api/v1/*`. |
| [`android/`](android/README.md) | Android / Android TV (Kotlin) | Placeholder | Planned native Android / Android TV app consuming `/api/v1/*`. |

## Building & Installing on Your Samsung TV

To build a signed `.wgt` for your own Samsung TV and install it over LAN (requires Tizen Studio with **TV Extensions** + **Samsung Certificate Extension** and Developer Mode enabled on the TV):

```bash
./clients/tizen/build.sh --profile <YourCertProfile> --deploy <TV_LAN_IP>
```

## Shared Multi-Client API (`/api/v1/*`)

- **Discovery & Auth:** `GET /api/v1/ping`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`, `POST /api/v1/auth/logout`
- **TV / Agent Device Pairing (6-digit code):** `POST /api/v1/auth/device/start`, `POST /api/v1/auth/device/poll`, `POST /api/v1/auth/device/approve` (or approve via `/account`)
- **Modules & Declarative UI Schemas:** `GET /api/v1/modules`, `GET /api/v1/modules/<name>/schema`, `GET /api/v1/modules/<name>/folders`, `GET /api/v1/modules/<name>/files`, `GET /api/v1/home`
- **Media & Personalization:** `GET /api/v1/media/thumb`, `GET /api/v1/media/stream` (HTTP Range), `POST /api/v1/media/hls/start`, `POST /api/v1/media/hls/stop`, `GET /api/v1/media/youtube/stream`, `GET /api/v1/media/content`, `POST /api/v1/media/rate`, `POST /api/v1/media/track`
