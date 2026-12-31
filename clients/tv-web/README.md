# Anagnorisis TV Web Client (`clients/tv-web/`)

A 100% offline, 10-foot YouTube-TV-style frontend designed for remote-control
consumption of your local and remote Anagnorisis libraries.

## Where It Runs
1. **In any browser at `/tv/`** (e.g. `http://anagnorisis.local:5001/tv/` or `http://localhost:5001/tv/`):
   - Automatically reuses your existing browser login cookie (or lets you sign in / pair).
   - Controlled with keyboard arrow keys + Enter + Backspace/Esc, or with a mouse.
2. **Packaged inside `clients/tizen/` for Samsung Smart TVs (Tizen 5.5+):**
   - Prompts for your server address on the first-run setup screen (or uses an optional build-time default via `build.sh --server ...`).
   - Signs in cleanly via a 6-character pairing code approved on `/account`, using a revocable Bearer token against `/api/v1/*`.

## Features
- **Home Shelves:** Horizontal recommendation rows across all your enabled modules (YouTube, Videos, Music, Images, Files, Text, WebSearch).
- **Full Module Parity:** Browse any module and its folder tree (including remote WebDAV/SFTP/SMB/FTP mounts) with all 3 search modes (`Name`, `Content`, `Metadata`), relevance order, temperature variety, special keywords (`recommendation`, `recent`, `rating`, `random`, `length`, `file_size`, `resolution`), and Find Similar.
- **Consumption Players:**
  - **Videos & YouTube:** Direct Play + automatic HLS fallback + Samsung `AVPlay` bridge, seek, auto-advance Up Next queue, YouTube quality switcher, and watch-history tracking.
  - **Music:** Full-screen player + persistent background mini-bar while browsing + play-rate tracking.
  - **Images:** Full-screen viewer + slideshow mode (using TV-safe resized thumbnails).
  - **Text & WebSearch:** Large-type 10-foot dark Markdown/text reader with D-pad scrolling.
- **Remote 0–10 Ratings:** Rate any item right inside the player (or press the Red remote key) — writes directly to your user database and portable `memory/` folder.
