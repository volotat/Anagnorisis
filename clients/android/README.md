# Android / Android TV Client (`clients/android/` — Placeholder)

Placeholder for the future native Android / Android TV (Kotlin + Jetpack Compose)
or shared mobile client.

## Planned Integration
- **Server connection:** Connects to your LAN/VPN server URL (e.g. `http://anagnorisis.local:5001` or HTTPS reverse proxy), verified via `GET /api/v1/ping`.
- **Authentication:** Username/password via `POST /api/v1/auth/login` or TV 6-digit device pairing via `/api/v1/auth/device/*`, storing the revocable Bearer token in EncryptedSharedPreferences.
- **Playback:** Media3 / ExoPlayer with `Authorization: Bearer <token>` headers for both Direct Play (`/api/v1/media/stream`) and server HLS (`/api/v1/media/hls/<id>/master.m3u8`), plus background audio playback service.
- **Consumption & Discovery:** Full multi-module browsing, semantic search, D-pad Leanback layout on Android TV, and 0–10 ratings via `POST /api/v1/media/rate`.
