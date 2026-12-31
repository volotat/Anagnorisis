# Anagnorisis Desktop Web Client (`clients/webapp/`)

The complete desktop & mobile-browser web application lives in this directory and is served directly by the Anagnorisis Flask host at `/`.

## Structure

- `templates/` — Core Jinja shells (`base.html`, `module_page.html`, `wiki.html`, `loading.html`, `_auth/`, `_admin/`, plus `_module_wrapper.html` as a legacy fallback for unmigrated third-party modules).
- `js/schema_renderer.js` — Universal schema-driven page engine that renders any module (`media_browser` or `training_dashboard`) automatically from its declarative `ui_schema.py`.
- `js/viewers.js` — Declarative viewers/players (`external_open`, `image_lightbox`, `audio_deck`, `video_hls`, `text_editor`, `youtube_player`, `markdown_reader`).
- `js/modals.js` — Declarative modal builders (`form_modal`, `file_upload_modal`, `remote_servers_panel`, `recrawl_modal`, `move_files_modal`).
- `js/train_dashboard.js` — Live Chart.js + LTTB training progress dashboard.
- `js/components/` — Reusable UI components (`SearchBarComponent`, `FileGridComponent`, `FolderViewComponent`, `PaginationComponent`, `StarRating`, `ContextMenuComponent`, `MetaEditor`, `ModuleMetaEditors`, `TaskManagerComponent`, `PlaylistManager`, `SongControlPanel`).
- `static/` — 100% offline vendored CSS, JS, fonts, PhotoSwipe, and unified app icons generated from `project_info/logos/v0.2.jpeg`.
