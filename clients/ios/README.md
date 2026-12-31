# iOS / iPadOS / tvOS Client (`clients/ios/` — Placeholder)

Placeholder for the future native iOS (SwiftUI) or shared mobile client.

## Planned Integration
- **Server connection:** Connects to your LAN/VPN server URL (e.g. `http://anagnorisis.local:5001` or HTTPS reverse proxy), verified via `GET /api/v1/ping`.
- **Authentication:** Username/password via `POST /api/v1/auth/login` or device pairing via `/api/v1/auth/device/*`, storing the revocable Bearer token in the iOS Keychain.
- **Playback:** Native `AVPlayer` for direct Range streams (`/api/v1/media/stream?api_key=...`) and server HLS streams (`/api/v1/media/hls/<id>/master.m3u8?api_key=...` — relative segments automatically propagate `api_key`).
- **Consumption & Discovery:** Full multi-module browsing, semantic search, background audio (`AVAudioSession`), offline caching, and 0–10 ratings via `POST /api/v1/media/rate`.
