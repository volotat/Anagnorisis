"""modules/files/serve.py — Unified 'Files' module listing all files available
to the signed-in user in a single Grid/List view.

Features:
  * Lists every non-hidden, non-sidecar file across all folders granted to the
    current user (or all configured local/remote servers for Admin).
  * Supports one-click media type filtering (All, Images, Audio, Videos, Text,
    Documents, Other) using the shared MediaTypeRegistry.
  * Supports unified filename search, multimodal semantic content search
    (ranking images, audio, videos, and text together in one vector space),
    semantic metadata search, Find Similar, rating/recommendation/size/random
    sorting, per-user StarRating, .meta viewing/editing, and Admin-only file
    move / send-to-trash actions.
  * Does NOT register duplicate GPU indexing schedulers — background embedding,
    describing, and evaluator scoring are already owned by the specialized
    modules and MetadataIndexer.
"""
from __future__ import annotations

import os
import traceback
from urllib.parse import urlsplit

import fs as _fs
import numpy as np
import send2trash
from flask import request

import anagnorisis_core.storage.virtual_file_system as vfs
from anagnorisis_core.media import extractors
from anagnorisis_core.media.media_types import get_registry
from anagnorisis_core.models.universal_evaluator import UniversalEvaluator
from anagnorisis_core.search.common_filters import CommonFilters
from anagnorisis_core.search.content_search import get_content_search
from anagnorisis_core.search.metadata_search import get_metadata_search
from anagnorisis_core.search.recommendation_engine import sort_files_by_recommendation
from anagnorisis_core.storage.file_paths import PathTraversalError, redact_url_credentials

import src.db_models as main_db_models
from src.app_factory.config_manager import ConfigManager
from src.app_factory.security_manager import SecurityManager
from src.file_manager import FileManager
from src.module_helpers import register_meta_handlers
from src.socket_events import CommonSocketEvents
from src.user_context import get_current_user, get_current_user_id, get_user_paths, normalize_root_url
from src.utils import convert_length

SUPPORTS_MULTI_USER = True

VALID_MEDIA_TYPE_FILTERS = frozenset({
    'all', 'images', 'audio', 'videos', 'text', 'documents', 'other',
})

# Remote PyFilesystem2 URL schemes permitted via the Admin Remote Servers UI.
# Local schemes (osfs://, file://, mem://, etc.) are intentionally excluded so
# the web UI can never widen host container filesystem access.
ALLOWED_REMOTE_SCHEMES = frozenset({
    'webdav', 'webdavs', 'dav', 'davs', 'sftp', 'ssh', 'smb', 'ftp', 'ftps', 's3',
})


def _is_local_server_url(url: str) -> bool:
    return isinstance(url, str) and url.strip().lower().startswith('osfs://')


def _validate_remote_server(name: str, url: str) -> tuple[str, str]:
    """Validate and normalize a remote server (name, url) pair.

    Raises ``ValueError`` with a user-friendly message on invalid input.
    """
    clean_name = (name or '').strip()
    if not clean_name:
        raise ValueError("Server name is required.")
    if len(clean_name) > 64:
        raise ValueError("Server name must be 64 characters or fewer.")
    if any(ord(ch) < 32 for ch in clean_name):
        raise ValueError("Server name contains invalid control characters.")

    raw_url = (url or '').strip()
    if not raw_url:
        raise ValueError("Server URL is required.")
    if '\x00' in raw_url or any(ord(ch) < 32 for ch in raw_url):
        raise ValueError("Server URL contains invalid characters.")

    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or '').lower()
    if scheme not in ALLOWED_REMOTE_SCHEMES:
        allowed_str = ', '.join(sorted(ALLOWED_REMOTE_SCHEMES))
        raise ValueError(
            f"Unsupported protocol '{scheme or '(none)'}'. "
            f"Allowed remote protocols: {allowed_str}."
        )
    if not parsed.hostname:
        raise ValueError("Server URL must include a valid host name or IP address.")

    # Reject any '..' path-traversal segments in the remote base path
    path_parts = [p for p in (parsed.path or '').replace('\\', '/').split('/') if p]
    if '..' in path_parts:
        raise ValueError("Server URL path must not contain '..' segments.")

    clean_url = raw_url.rstrip('/') + '/'
    return clean_name, clean_url


def _get_local_text_preview(file_path: str) -> str:
    """Read a short preview snippet for local text files (never downloads remote files)."""
    if not vfs.is_local_url(file_path):
        return ''
    try:
        base_url, path_in_fs = vfs.resolve_base_and_path_from_url(file_path)
        with _fs.open_fs(base_url) as my_fs:
            with my_fs.open(path_in_fs, 'rb') as fh:
                content_bytes = fh.read(4096)
                content = content_bytes.decode('utf-8', errors='ignore')
                preview = '\n'.join(content.splitlines()[:15])
                if len(preview) > 350:
                    preview = preview[:350] + '...'
                return preview
    except Exception:
        return ''


class _UnifiedContentEngine:
    """Thin adapter over the shared multimodal ContentSearch cache & query model.

    All media types share a single multimodal vector space and cache prefix, so
    reading cached content embeddings and embedding text/file queries works
    across mixed file types out of the box. Per-file metadata and content-hash
    lookups dispatch to the matching media type's engine via MediaTypeRegistry.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.registry = get_registry(cfg)
        # Base engine holds the shared omni embedder, query embedder, and cache.
        self._base = get_content_search(cfg, 'images')
        self._per_type = {}

    def _engine_for_file(self, file_path: str):
        mtype = self.registry.for_file(file_path)
        if mtype is None:
            return None
        if mtype.name not in self._per_type:
            self._per_type[mtype.name] = get_content_search(self.cfg, mtype)
        return self._per_type[mtype.name]

    @property
    def model_hash(self):
        return self._base.model_hash

    @property
    def embedding_dim(self):
        return self._base.embedding_dim

    def initiate(self, models_folder: str):
        self._base.initiate(models_folder)

    def process_text(self, text: str):
        return self._base.process_text(text)

    def embed_query_file(self, file_path: str):
        return self._base.embed_query_file(file_path)

    def process_files(self, file_paths, callback=None, media_folder=None,
                      generate_embs_if_not_in_cache: bool = False, **kwargs):
        return self._base.process_files(
            file_paths,
            callback=callback,
            media_folder=media_folder,
            generate_embs_if_not_in_cache=generate_embs_if_not_in_cache,
            **kwargs,
        )

    def compare(self, file_embeddings, query_embedding):
        return self._base.compare(file_embeddings, query_embedding)

    def get_file_hash(self, file_path: str):
        eng = self._engine_for_file(file_path)
        if eng is not None:
            return eng.get_file_hash(file_path)
        return self._base.get_file_hash(file_path)

    def get_metadata(self, file_path: str) -> dict:
        eng = self._engine_for_file(file_path)
        if eng is not None:
            try:
                return eng.get_metadata(file_path) or {}
            except Exception:
                return {}
        try:
            return extractors.read('stat', file_path) or {}
        except Exception:
            return {}


class FilesModuleServer:
    """Controller for the unified 'Files' module."""

    def __init__(self, app, socketio, cfg, data_folder):
        self.app = app
        self.socketio = socketio
        self.cfg = cfg
        self.data_folder = data_folder
        self.cse = CommonSocketEvents(socketio, module_name="files")
        # Virtual "/" root spans all configured servers for Admin and all
        # granted folders for non-admin users.
        self.media_directory = "/"

    def initialize(self):
        self.cse.show_loading_status('Initializing unified files search engine...')
        self.registry = get_registry(self.cfg)
        self.content_engine = _UnifiedContentEngine(self.cfg)
        self.content_engine.initiate(models_folder=self.cfg.main.embedding_models_path)

        self.cse.show_loading_status('Initializing universal evaluator...')
        self.evaluator = UniversalEvaluator()

        self.cse.show_loading_status('Setting up file manager...')
        # media_formats=None enables all-files mode (every non-hidden, non-sidecar file)
        self.file_manager = FileManager(
            app=self.app,
            cfg=self.cfg,
            media_directory=self.media_directory,
            engine=self.content_engine,
            module_name="files",
            media_formats=None,
            socketio=self.socketio,
            db_schema=main_db_models.FilesLibrary,
        )

        self.cse.show_loading_status('Initializing metadata search...')
        self.metadata_search_engine = get_metadata_search(self.cfg)

        self.cse.show_loading_status('Setting up search filters...')
        self.common_filters = CommonFilters(
            engine=self.content_engine,
            metadata_engine=self.metadata_search_engine,
            common_socket_events=self.cse,
            media_directory=self.media_directory,
            db_schema=main_db_models.FilesLibrary,
            user_id_provider=get_current_user_id,
        )

        self.cse.show_loading_status('Registering socket events...')
        self._register_socket_events()
        self.cse.show_loading_status('Files module ready!')

    def _register_socket_events(self):
        self.socketio.on_event('emit_files_page_get_folders', self.handle_get_folders)
        self.socketio.on_event('emit_files_page_get_files', self.handle_get_files)
        self.socketio.on_event('emit_files_page_move_files', self.handle_move_files)
        self.socketio.on_event('emit_files_page_open_file_in_folder', self.handle_open_file_in_folder)

        # Remote server management (strictly Admin-only; lives exclusively in the
        # 'files' module while all other modules automatically inherit the updated
        # app.user_cfg.servers list).
        self.socketio.on_event('emit_files_page_list_servers', self.handle_list_servers)
        self.socketio.on_event('emit_files_page_add_server', self.handle_add_server)
        self.socketio.on_event('emit_files_page_update_server', self.handle_update_server)
        self.socketio.on_event('emit_files_page_remove_server', self.handle_remove_server)
        self.socketio.on_event('emit_files_page_test_server', self.handle_test_server)

        if os.environ.get('ALLOW_FILE_DELETION', '').lower() == 'true':
            self.socketio.on_event('emit_files_page_send_files_to_trash', self.handle_send_files_to_trash)

        # Shared .meta editor (Admin-only write, read-only for regular users)
        # and full AI search description viewer.
        register_meta_handlers(self.socketio, 'files', self.metadata_search_engine)

    def _classify_media_type(self, file_path: str) -> str:
        mtype = self.registry.for_file(file_path)
        return mtype.name if mtype is not None else 'other'

    # -------------------------------------------------------------------------
    # SOCKET EVENT HANDLERS
    # -------------------------------------------------------------------------

    def handle_get_folders(self, data):
        """Return the user-scoped folder tree via FileManager."""
        path = (data or {}).get('path', '')
        return self.file_manager.get_folders(path)

    def handle_get_files(self, data):
        """Return paginated, filtered, sorted files across all accessible folders."""
        data = data or {}
        current_user = get_current_user()
        current_uid = getattr(current_user, 'id', None)
        user_model_hash = (
            self.evaluator.get_model_hash_for_path(
                get_user_paths(current_user, app=self.app).evaluator_model_path
            )
            if current_user is not None and not getattr(current_user, 'is_ephemeral', False)
            else None
        )

        media_type_filter = str(
            data.get('media_type_filter') or data.get('media_type') or 'all'
        ).strip().lower()
        if media_type_filter not in VALID_MEDIA_TYPE_FILTERS:
            media_type_filter = 'all'

        file_filter = None
        if media_type_filter != 'all':
            def _matches_type(fp: str, expected=media_type_filter) -> bool:
                return self._classify_media_type(fp) == expected
            file_filter = _matches_type

        def filter_by_recommendation(all_files, _text_query):
            self.cse.show_search_status("Sorting files by recommendation...")
            rows_by_path = {}
            if current_uid is not None:
                BATCH = 500
                for i in range(0, len(all_files), BATCH):
                    batch = all_files[i:i + BATCH]
                    rows = main_db_models.FilesLibrary.query.with_entities(
                        main_db_models.FilesLibrary.file_path,
                        main_db_models.FilesLibrary.user_rating,
                        main_db_models.FilesLibrary.model_rating,
                    ).filter(
                        main_db_models.FilesLibrary.user_id == current_uid,
                        main_db_models.FilesLibrary.file_path.in_(batch),
                    ).all()
                    for r in rows:
                        rows_by_path[r.file_path] = r

            items = []
            for fp in all_files:
                r = rows_by_path.get(fp)
                items.append({
                    'file_path': fp,
                    'user_rating': r.user_rating if r else None,
                    'model_rating': r.model_rating if r else None,
                    'full_play_count': 0,
                    'skip_count': 0,
                    'last_played': None,
                })
            return np.array(sort_files_by_recommendation(all_files, items), dtype=np.float32)

        filters = {
            "by_file": self.common_filters.filter_by_file,
            "by_text": self.common_filters.filter_by_text,
            "file_size": self.common_filters.filter_by_file_size,
            "random": self.common_filters.filter_by_random,
            "rating": self.common_filters.filter_by_rating,
            "recommendation": filter_by_recommendation,
        }

        def get_file_info(full_path: str) -> dict:
            media_type = self._classify_media_type(full_path)
            ext = os.path.splitext(full_path)[1].lower()

            files_item = (
                main_db_models.FilesLibrary.query.filter_by(
                    user_id=current_uid, file_path=full_path
                ).first()
                if current_uid is not None
                else None
            )
            user_rating = files_item.user_rating if files_item else None
            model_rating = files_item.model_rating if files_item else None
            rating_is_stale = (
                model_rating is not None
                and user_model_hash is not None
                and files_item is not None
                and files_item.model_hash != user_model_hash
            )

            info = {
                "media_type": media_type,
                "extension": ext,
                "user_rating": user_rating,
                "model_rating": model_rating,
                "rating_is_stale": rating_is_stale,
            }

            # Lightweight type-specific preview details (never downloads remote files)
            if media_type == 'images':
                meta = self.content_engine.get_metadata(full_path)
                if meta.get('resolution'):
                    info["resolution"] = meta['resolution']
            elif media_type == 'audio':
                meta = self.content_engine.get_metadata(full_path)
                if meta.get('artist'):
                    info["artist"] = meta['artist']
                if meta.get('title'):
                    info["title"] = meta['title']
                if meta.get('duration'):
                    info["length"] = convert_length(meta['duration'])
            elif media_type == 'videos':
                if vfs.is_local_url(full_path):
                    _, local_path = vfs.resolve_base_and_path_from_url(full_path)
                    if os.path.isfile(local_path + '.preview.png'):
                        info["preview_path"] = full_path + '.preview.png'
            elif media_type == 'text':
                info["preview_text"] = _get_local_text_preview(full_path)

            return info

        _allowed = {'path', 'pagination', 'limit', 'text_query', 'seed', 'mode', 'order', 'temperature'}
        input_params = {k: v for k, v in data.items() if k in _allowed}
        input_params.update({
            "filters": filters,
            "get_file_info": get_file_info,
            "file_filter": file_filter,
        })
        return self.file_manager.get_files(**input_params)

    def handle_move_files(self, data):
        """Move selected files (and their .meta sidecars) to a target folder (Admin-only)."""
        sid = getattr(request, 'sid', None)
        user = get_current_user()
        if user is None or not getattr(user, 'can_write_files', False):
            print("[Security][FilesModuleServer] Blocked non-admin move_files attempt")
            self.socketio.emit(
                'emit_files_page_show_error',
                {'message': 'Forbidden: read-only users cannot move files.'},
                room=sid,
            )
            return {'error': 'Forbidden'}

        try:
            files = (data or {}).get('files') or []
            target_folder = (data or {}).get('target_folder', '')

            if not files:
                self.socketio.emit(
                    'emit_files_page_show_error',
                    {'message': 'No files selected to move.'},
                    room=sid,
                )
                return {'error': 'No files selected'}

            try:
                target_authz = SecurityManager.authorize_path(self.app, target_folder)
            except PathTraversalError as exc:
                print(f"[Security][FilesModuleServer] Blocked unauthorized move target: {exc}")
                self.socketio.emit(
                    'emit_files_page_show_error',
                    {'message': 'Access denied: target folder is outside allowed roots.'},
                    room=sid,
                )
                return {'error': 'Forbidden'}

            target_base_url = target_authz.base_url
            target_path_in_fs = target_authz.path_in_fs
            moved_count = 0
            errors = []

            for idx, file_path in enumerate(files):
                try:
                    src_authz = SecurityManager.authorize_path(self.app, file_path)
                    src_base_url = src_authz.base_url
                    src_path_in_fs = src_authz.path_in_fs
                    base_name = os.path.basename(src_path_in_fs)
                    if not base_name or base_name.startswith('.'):
                        raise PathTraversalError(f"Invalid filename: {file_path}")

                    self.cse.show_search_status(f"Moving file {idx + 1}/{len(files)}: {base_name}")
                    dest_path_in_fs = _fs.path.join(target_path_in_fs, base_name)
                    SecurityManager.authorize_path(
                        self.app, vfs.join_fs_url(target_base_url, dest_path_in_fs)
                    )

                    with _fs.open_fs(src_base_url) as src_fs, _fs.open_fs(target_base_url) as dest_fs:
                        if not dest_fs.isdir(target_path_in_fs):
                            dest_fs.makedirs(target_path_in_fs, recreate=True)

                        if dest_fs.exists(dest_path_in_fs):
                            name, ext = os.path.splitext(base_name)
                            counter = 1
                            while dest_fs.exists(_fs.path.join(target_path_in_fs, f"{name}_{counter}{ext}")):
                                counter += 1
                            dest_path_in_fs = _fs.path.join(target_path_in_fs, f"{name}_{counter}{ext}")

                        _fs.copy.copy_file(src_fs, src_path_in_fs, dest_fs, dest_path_in_fs)
                        src_fs.remove(src_path_in_fs)
                        moved_count += 1

                        # Move associated .meta sidecar if present
                        meta_src = src_path_in_fs + '.meta'
                        if src_fs.exists(meta_src):
                            try:
                                meta_dest = dest_path_in_fs + '.meta'
                                _fs.copy.copy_file(src_fs, meta_src, dest_fs, meta_dest)
                                src_fs.remove(meta_src)
                            except Exception as meta_err:
                                print(f"[FilesModuleServer] Warning: failed to move .meta for {file_path}: {meta_err}")

                    new_full_path = vfs.join_fs_url(target_base_url, dest_path_in_fs)
                    db_items = main_db_models.FilesLibrary.query.filter_by(file_path=file_path).all()
                    if db_items:
                        for db_item in db_items:
                            db_item.file_path = new_full_path
                        main_db_models.db.session.commit()
                except Exception as exc:
                    errors.append(f"{os.path.basename(str(file_path))}: {exc}")
                    print(f"[FilesModuleServer] Error moving {file_path}: {exc}")

            result_message = f"Successfully moved {moved_count} file(s)"
            if errors:
                result_message += f". {len(errors)} error(s) occurred."

            self.socketio.emit('emit_files_page_move_complete', {
                'success': True,
                'moved_count': moved_count,
                'total_count': len(files),
                'errors': errors,
                'message': result_message,
            }, room=sid)
            self.cse.show_search_status(result_message, force=True)
            return {'ok': True, 'moved_count': moved_count, 'errors': errors}
        except Exception as exc:
            print(f"[FilesModuleServer] Critical error in move_files: {exc}")
            traceback.print_exc()
            self.socketio.emit(
                'emit_files_page_show_error',
                {'message': f"Error moving files: {exc}"},
                room=sid,
            )
            return {'error': str(exc)}

    def handle_send_files_to_trash(self, files):
        """Move selected local files to OS trash (Admin-only, requires ALLOW_FILE_DELETION=true)."""
        user = get_current_user()
        if user is None or not getattr(user, 'can_write_files', False):
            print("[Security][FilesModuleServer] Blocked non-admin trash attempt")
            return {'error': 'Forbidden'}

        deleted = 0
        for file_path in (files or ()):
            try:
                authz = SecurityManager.authorize_path(self.app, file_path, require_local=True)
            except PathTraversalError as exc:
                print(f"[Security][FilesModuleServer] Blocked unauthorized trash target: {exc}")
                continue
            if os.path.isfile(authz.local_path):
                send2trash.send2trash(authz.local_path)
                deleted += 1
        return {'ok': True, 'deleted': deleted}

    def handle_open_file_in_folder(self, file_path):
        """Reveal a local file in the host file manager (Admin-only)."""
        user = get_current_user()
        if user is None or not getattr(user, 'can_write_files', False):
            return {'error': 'Forbidden'}
        try:
            authz = SecurityManager.authorize_path(self.app, file_path, require_local=True)
        except PathTraversalError as exc:
            print(f"[Security][FilesModuleServer] Blocked open_file_in_folder: {exc}")
            return {'error': 'Forbidden'}
        import src.file_manager as file_manager
        file_manager.open_file_in_folder(authz.local_path)
        return {'ok': True}

    # -------------------------------------------------------------------------
    # ADMIN-ONLY REMOTE SERVER MANAGEMENT (shared live with all modules)
    # -------------------------------------------------------------------------

    def _raw_servers_list(self) -> list[dict]:
        """Snapshot current configured servers as plain dicts."""
        user_cfg = getattr(self.app, 'user_cfg', None)
        raw = getattr(user_cfg, 'servers', None) if user_cfg is not None else None
        out = []
        for srv in (raw or ()):
            name = (srv.get('name') if hasattr(srv, 'get') else getattr(srv, 'name', '')) or ''
            url = (srv.get('url') if hasattr(srv, 'get') else getattr(srv, 'url', '')) or ''
            if name and url:
                out.append({'name': str(name), 'url': str(url)})
        return out

    def _serialize_servers_for_ui(self) -> list[dict]:
        """Format servers for the Admin Remote Servers modal (redacting any passwords)."""
        walker = self.file_manager._walker
        rows = []
        for idx, srv in enumerate(self._raw_servers_list()):
            url = srv['url']
            redacted = redact_url_credentials(url)
            rows.append({
                'index': idx,
                'name': srv['name'],
                'display_url': redacted,
                'has_credentials': redacted != url,
                'is_local': _is_local_server_url(url),
                'is_available': walker.availability(url),
            })
        return rows

    def _prune_folder_grants_under(self, removed_url: str) -> None:
        """Delete any per-user folder grants pointing inside a removed remote server."""
        try:
            prefix = normalize_root_url(removed_url)
        except ValueError:
            return
        rows = main_db_models.UserFolderPermission.query.all()
        deleted = 0
        for row in rows:
            if row.root_url and row.root_url.startswith(prefix):
                main_db_models.db.session.delete(row)
                deleted += 1
        if deleted:
            main_db_models.db.session.commit()

    def _require_admin_user(self):
        user = get_current_user()
        if user is None or not getattr(user, 'is_admin', False):
            return None
        return user

    def handle_list_servers(self, _data=None):
        """Return configured servers + live availability (Admin-only)."""
        if self._require_admin_user() is None:
            return {'error': 'Forbidden: admin permission required'}
        return {'ok': True, 'servers': self._serialize_servers_for_ui()}

    def handle_add_server(self, data):
        """Add a new remote server and persist to project_config/config.yaml (Admin-only)."""
        if self._require_admin_user() is None:
            print("[Security][FilesModuleServer] Blocked non-admin add_server attempt")
            return {'error': 'Forbidden: admin permission required'}

        data = data or {}
        try:
            name, url = _validate_remote_server(data.get('name', ''), data.get('url', ''))
        except ValueError as exc:
            return {'error': str(exc)}

        servers = self._raw_servers_list()
        if any(s['name'].casefold() == name.casefold() for s in servers):
            return {'error': f"A server named '{name}' already exists."}
        if any(s['url'].rstrip('/') == url.rstrip('/') for s in servers):
            return {'error': "A server with this URL is already configured."}

        servers.append({'name': name, 'url': url})
        ConfigManager.save_user_servers(self.app, servers)
        self.file_manager._walker.refresh_servers()
        print(f"[FilesModuleServer] Added remote server '{name}' ({redact_url_credentials(url)})")
        return {'ok': True, 'servers': self._serialize_servers_for_ui()}

    def handle_update_server(self, data):
        """Edit an existing remote server's name and/or URL (Admin-only)."""
        if self._require_admin_user() is None:
            print("[Security][FilesModuleServer] Blocked non-admin update_server attempt")
            return {'error': 'Forbidden: admin permission required'}

        data = data or {}
        old_name = (data.get('old_name') or '').strip()
        if not old_name:
            return {'error': 'Missing server identifier.'}

        servers = self._raw_servers_list()
        target_idx = next(
            (i for i, s in enumerate(servers) if s['name'] == old_name),
            None,
        )
        if target_idx is None:
            return {'error': f"Server '{old_name}' not found."}

        old_entry = servers[target_idx]
        if _is_local_server_url(old_entry['url']):
            return {'error': 'The built-in Local media server cannot be edited here.'}

        submitted_url = (data.get('url') or '').strip()
        # If Admin edited only the name and left the redacted display URL untouched,
        # keep the existing URL (preserving embedded credentials cleanly).
        if not submitted_url or submitted_url == redact_url_credentials(old_entry['url']):
            submitted_url = old_entry['url']

        try:
            new_name, new_url = _validate_remote_server(data.get('name', ''), submitted_url)
        except ValueError as exc:
            return {'error': str(exc)}

        for i, s in enumerate(servers):
            if i == target_idx:
                continue
            if s['name'].casefold() == new_name.casefold():
                return {'error': f"Another server named '{new_name}' already exists."}
            if s['url'].rstrip('/') == new_url.rstrip('/'):
                return {'error': "Another server with this URL already exists."}

        old_url = old_entry['url']
        servers[target_idx] = {'name': new_name, 'url': new_url}
        ConfigManager.save_user_servers(self.app, servers)
        if old_url.rstrip('/') != new_url.rstrip('/'):
            self._prune_folder_grants_under(old_url)
        self.file_manager._walker.refresh_servers()
        print(f"[FilesModuleServer] Updated remote server '{old_name}' -> '{new_name}' ({redact_url_credentials(new_url)})")
        return {'ok': True, 'servers': self._serialize_servers_for_ui()}

    def handle_remove_server(self, data):
        """Remove a configured remote server and persist to project_config/config.yaml (Admin-only)."""
        if self._require_admin_user() is None:
            print("[Security][FilesModuleServer] Blocked non-admin remove_server attempt")
            return {'error': 'Forbidden: admin permission required'}

        target_name = ((data or {}).get('name') or '').strip()
        if not target_name:
            return {'error': 'Missing server name.'}

        servers = self._raw_servers_list()
        target_idx = next(
            (i for i, s in enumerate(servers) if s['name'] == target_name),
            None,
        )
        if target_idx is None:
            return {'error': f"Server '{target_name}' not found."}

        target = servers[target_idx]
        if _is_local_server_url(target['url']):
            return {'error': 'The built-in Local media server cannot be removed.'}

        del servers[target_idx]
        ConfigManager.save_user_servers(self.app, servers)
        self._prune_folder_grants_under(target['url'])
        self.file_manager._walker.refresh_servers()
        print(f"[FilesModuleServer] Removed remote server '{target_name}'")
        return {'ok': True, 'servers': self._serialize_servers_for_ui()}

    def handle_test_server(self, data):
        """Test connectivity to a candidate remote URL or existing server (Admin-only)."""
        if self._require_admin_user() is None:
            return {'error': 'Forbidden: admin permission required'}

        data = data or {}
        existing_name = (data.get('name') or '').strip()
        raw_url = (data.get('url') or '').strip()

        test_url = None
        if existing_name and not raw_url:
            match = next((s for s in self._raw_servers_list() if s['name'] == existing_name), None)
            if match is None:
                return {'error': f"Server '{existing_name}' not found."}
            test_url = match['url']
        else:
            # If Admin clicked Test while editing and left the redacted URL, use the stored URL
            if existing_name:
                match = next((s for s in self._raw_servers_list() if s['name'] == existing_name), None)
                if match is not None and raw_url == redact_url_credentials(match['url']):
                    test_url = match['url']
            if test_url is None:
                try:
                    _, test_url = _validate_remote_server('test', raw_url)
                except ValueError as exc:
                    return {'ok': False, 'available': False, 'error': str(exc)}

        if _is_local_server_url(test_url):
            return {'ok': True, 'available': True, 'message': 'Local media storage is accessible.'}

        try:
            base_url, path_in_fs = vfs.resolve_base_and_path_from_url(test_url)
            with _fs.open_fs(base_url) as remote_fs:
                entries = list(remote_fs.listdir(path_in_fs))
            self.file_manager._walker._update_availability(test_url, True)
            return {
                'ok': True,
                'available': True,
                'message': f"Connected ({len(entries)} item(s) at root).",
            }
        except Exception as exc:
            self.file_manager._walker._update_availability(test_url, False)
            safe_err = redact_url_credentials(str(exc))
            return {
                'ok': False,
                'available': False,
                'error': f"Connection failed: {safe_err}",
            }


def register_module(app, socketio, cfg, data_folder):
    module_server = FilesModuleServer(app, socketio, cfg, data_folder)
    module_server.initialize()
    return module_server
