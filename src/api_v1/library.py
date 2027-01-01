"""src/api_v1/library.py — Dynamic module catalog, declarative UI schemas, folders,
search/filter, and Home recommendation shelves.

Delegates data queries to each module's server handler (core modules via
``app.registered_modules`` and external modules like ``YouTube`` and
``WebSearch`` via ``app.socketio_handlers``), and exposes each module's
declarative structural UI schema from ``src/module_ui_schema.py`` so every
client (desktop webapp, TV web, Samsung Tizen, future iOS & Android) builds
its interface automatically from the same server-side source of truth.
"""
from __future__ import annotations

import os
import random
import time
from urllib.parse import quote

from flask import current_app, jsonify, request
from omegaconf import OmegaConf

from anagnorisis_core.media.media_types import (
    MediaTypeRegistry,
    bundled_media_types_dir,
    get_registry,
)
from src.module_ui_schema import (
    get_module_ui_schema,
    module_title,
    order_module_names,
)
from src.user_context import get_allowed_module_names, get_current_user
from . import api_v1_bp


# Containers that smart TVs and browsers can usually Direct Play via HTML5
# <video> without server-side FFmpeg HLS transcoding. All other video formats
# default to HLS.
_DIRECT_PLAY_VIDEO_EXTS = frozenset({'.mp4', '.m4v', '.webm'})

# Maps MediaTypeRegistry plural names to the singular API v1 media_type contract.
_REGISTRY_TO_API_TYPE = {
    'videos': 'video',
    'audio': 'audio',
    'images': 'image',
    'text': 'text',
    'documents': 'document',
}

_FALLBACK_REGISTRY: MediaTypeRegistry | None = None


def _lookup_registry_type(file_path: str) -> str | None:
    """Resolve *file_path*'s media type through the shared MediaTypeRegistry."""
    global _FALLBACK_REGISTRY
    if not file_path:
        return None
    cfg = getattr(current_app, 'cfg', None)
    if cfg is not None and OmegaConf.select(cfg, 'media_types', default=None):
        mt = get_registry(cfg).for_file(file_path)
        return mt.name if mt is not None else None
    if _FALLBACK_REGISTRY is None:
        yaml_path = os.path.join(bundled_media_types_dir(), 'media_types.yaml')
        _FALLBACK_REGISTRY = MediaTypeRegistry(OmegaConf.load(yaml_path))
    mt = _FALLBACK_REGISTRY.for_file(file_path)
    return mt.name if mt is not None else None


def _get_module_handlers(app, module_name: str):
    """Return ``(get_folders_fn, get_files_fn)`` for *module_name*, or ``(None, None)``."""
    registered = getattr(app, 'registered_modules', {}) or {}
    instance = registered.get(module_name)
    if instance is not None:
        gf = getattr(instance, 'handle_get_folders', None)
        gl = getattr(instance, 'handle_get_files', None)
        if callable(gf) and callable(gl):
            return gf, gl

    handlers = getattr(app, 'socketio_handlers', {}) or {}
    lower = module_name.lower()
    folder_candidates = (
        f'emit_{module_name}_get_folders',
        f'emit_{lower}_page_get_folders',
        f'emit_{module_name}_page_get_folders',
    )
    files_candidates = (
        f'emit_{module_name}_get_files',
        f'emit_{lower}_page_get_files',
        f'emit_{module_name}_page_get_files',
    )
    gf = next((handlers[k] for k in folder_candidates if k in handlers), None)
    gl = next((handlers[k] for k in files_candidates if k in handlers), None)
    return gf, gl


def _get_client_modules(app, user, *, client_type: str = 'tv') -> list[dict]:
    """Return ordered declarative UI schemas for every module allowed for *user*.

    Authoritative order across all clients:
      ``files`` -> ``images`` -> ``music`` -> ``text`` -> ``videos`` ->
      external modules -> tool modules (web only, e.g. ``train``).
    """
    extension_names = list(getattr(app, 'extension_names', []) or [])
    allowed = set(get_allowed_module_names(app, user, extension_names))
    include_tools = (client_type == 'web')
    ordered = order_module_names(allowed, include_tools=include_tools)

    result = []
    for name in ordered:
        schema = get_module_ui_schema(app, name)
        supported_clients = schema.get('clients') or ['web', 'tv', 'mobile']
        if client_type and client_type not in supported_clients:
            continue
        gf, gl = _get_module_handlers(app, name)
        entry = dict(schema)
        if entry.get('page_type') == 'training_dashboard':
            handlers = getattr(app, 'socketio_handlers', {}) or {}
            entry['ready'] = bool(handlers.get('emit_train_page_get_training_status'))
        else:
            entry['ready'] = bool(gf and gl)
        result.append(entry)
    return result


def _guess_media_type(module_name: str, file_path: str, file_info: dict) -> str:
    if module_name == 'YouTube':
        return 'youtube'
    if module_name == 'WebSearch':
        return 'web'
    if module_name == 'videos':
        return 'video'
    if module_name == 'music':
        return 'audio'
    if module_name == 'images':
        return 'image'
    if module_name == 'text':
        return 'text'

    # Unified 'files' module or generic module
    mt = (file_info.get('media_type') or '').lower()
    if mt in ('videos', 'video'):
        return 'video'
    if mt in ('audio', 'music'):
        return 'audio'
    if mt in ('images', 'image'):
        return 'image'
    if mt == 'text':
        return 'text'
    if mt in ('documents', 'document'):
        return 'document'

    reg_name = _lookup_registry_type(file_path)
    if reg_name is not None:
        return _REGISTRY_TO_API_TYPE.get(reg_name, 'other')
    return 'other'


def _normalize_item(module_name: str, raw: dict) -> dict:
    """Convert any module's file entry into a uniform API v1 media item."""
    file_path = raw.get('file_path') or raw.get('full_path') or ''
    base_name = raw.get('base_name') or os.path.basename(file_path)
    file_info = raw.get('file_info') or {}
    media_type = _guess_media_type(module_name, file_path, file_info)

    title = file_info.get('title') or base_name
    subtitle = ''
    thumb_url = None
    stream_url = None
    needs_hls = False
    youtube_id = file_info.get('youtube_id') or None
    duration = file_info.get('duration') or file_info.get('length') or None

    if media_type == 'youtube':
        author = file_info.get('author') or ''
        pub = (file_info.get('publish_date') or '')[:10]
        parts = [p for p in (author, duration, pub) if p]
        subtitle = ' · '.join(parts)
        prev_rel = file_info.get('preview_path')
        if prev_rel:
            thumb_url = f"/api/v1/media/thumb?module=YouTube&rel={quote(prev_rel, safe='')}&w=480"
        if youtube_id:
            stream_url = f"/youtube_stream/{quote(youtube_id, safe='')}?quality=1080"

    elif media_type == 'web':
        domain = file_info.get('domain') or ''
        crawl = (file_info.get('crawl_date') or '')[:10]
        subtitle = ' · '.join(p for p in (domain, crawl) if p)

    elif media_type == 'video':
        ext = os.path.splitext(file_path.lower())[1]
        is_remote = bool(file_path) and not file_path.startswith('osfs://')
        needs_hls = (ext not in _DIRECT_PLAY_VIDEO_EXTS) or is_remote
        stream_url = f"/api/v1/media/stream?path={quote(file_path, safe='')}"
        preview_path = file_info.get('preview_path')
        if preview_path:
            thumb_url = f"/api/v1/media/thumb?path={quote(preview_path, safe='')}&w=480"
        parts = [p for p in (file_info.get('file_size') or raw.get('file_size'), duration if duration and duration != 'N/A' else None) if p]
        subtitle = ' · '.join(str(p) for p in parts)

    elif media_type == 'audio':
        stream_url = f"/api/v1/media/stream?path={quote(file_path, safe='')}"
        artist = file_info.get('artist') or ''
        album = file_info.get('album') or ''
        dur = file_info.get('duration') or file_info.get('length') or ''
        subtitle = ' · '.join(str(p) for p in (artist, album, dur) if p and p != 'N/A')
        if not subtitle:
            subtitle = str(raw.get('file_size') or '')

    elif media_type == 'image':
        stream_url = f"/api/v1/media/stream?path={quote(file_path, safe='')}"
        thumb_url = f"/api/v1/media/thumb?path={quote(file_path, safe='')}&w=480"
        res = file_info.get('resolution')
        sz = raw.get('file_size') or file_info.get('file_size')
        subtitle = ' · '.join(str(p) for p in (res, sz) if p and p != 'N/A')

    else:
        if file_path:
            stream_url = f"/api/v1/media/stream?path={quote(file_path, safe='')}"
        subtitle = str(raw.get('file_size') or file_info.get('file_size') or '')

    # Clean up numeric ratings so JSON is always float or None
    def _clean_float(val):
        if val is None:
            return None
        try:
            f = float(val)
            return round(f, 3)
        except (TypeError, ValueError):
            return None

    return {
        'module': module_name,
        'file_path': file_path,
        'base_name': base_name,
        'title': title,
        'subtitle': subtitle,
        'media_type': media_type,
        'thumb_url': thumb_url,
        'stream_url': stream_url,
        'needs_hls': needs_hls,
        'youtube_id': youtube_id,
        'url': file_info.get('url') or None,
        'duration': duration if duration != 'N/A' else None,
        'duration_seconds': file_info.get('duration_seconds'),
        'file_size': raw.get('file_size') or file_info.get('file_size'),
        'user_rating': _clean_float(file_info.get('user_rating')),
        'model_rating': _clean_float(file_info.get('model_rating')),
        'rating_is_stale': bool(file_info.get('rating_is_stale', False)),
        'search_score': _clean_float(raw.get('search_score')),
        'preview_text': file_info.get('preview_text') or file_info.get('text_preview') or None,
        'hash': raw.get('hash') or None,
        'file_info': file_info,
    }


def _query_module_files(app, module_name: str, *, path: str = '', page: int = 1,
                        limit: int = 24, text_query: str = '', mode: str = 'file-name',
                        order: str = 'most-relevant', temperature: float = 0.0,
                        seed=None, media_type: str = 'all') -> dict:
    """Invoke a module's ``get_files`` handler and return normalized API v1 data."""
    _gf, get_files_fn = _get_module_handlers(app, module_name)
    if get_files_fn is None:
        return {
            'ok': False,
            'ready': False,
            'error': f"Module '{module_name}' is still initializing or unavailable.",
        }

    if seed is None:
        seed = random.randint(1, 10**9)

    payload = {
        'path': path,
        'pagination': (page - 1) * limit,
        'limit': limit,
        'text_query': text_query,
        'mode': mode,
        'order': order,
        'temperature': temperature,
        'seed': seed,
    }
    if module_name == 'files':
        payload['media_type'] = media_type or 'all'
        payload['media_type_filter'] = media_type or 'all'

    t0 = time.monotonic()
    raw_resp = get_files_fn(payload) or {}
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    if isinstance(raw_resp, dict) and raw_resp.get('error'):
        return {'ok': False, 'error': raw_resp['error']}

    raw_items = raw_resp.get('files_data') or []
    total_files = int(raw_resp.get('total_files') or len(raw_items))
    total_pages = max(1, (total_files + limit - 1) // limit) if total_files > 0 else 1

    return {
        'ok': True,
        'ready': True,
        'module': module_name,
        'path': path,
        'page': page,
        'limit': limit,
        'total_files': total_files,
        'total_pages': total_pages,
        'unindexed_count': int(raw_resp.get('unindexed_count') or 0),
        'seed': seed,
        'elapsed_ms': elapsed_ms,
        'items': [_normalize_item(module_name, item) for item in raw_items],
    }


def _check_module_access(module_name: str, *, allow_tools: bool = False):
    user = get_current_user()
    if user is None:
        return None, (jsonify({'ok': False, 'error': 'Unauthorized'}), 401)
    extension_names = list(getattr(current_app, 'extension_names', []) or [])
    allowed = get_allowed_module_names(current_app, user, extension_names)
    if module_name not in allowed:
        return None, (jsonify({'ok': False, 'error': 'Forbidden'}), 403)
    if not allow_tools:
        schema = get_module_ui_schema(current_app, module_name)
        if schema.get('category') == 'tool':
            return None, (jsonify({'ok': False, 'error': 'Forbidden'}), 403)
    return user, None


@api_v1_bp.route('/modules', methods=['GET'], endpoint='list_modules')
def list_modules():
    """Return ordered declarative UI schemas for every module allowed for the
    signed-in user.

    Optional query parameter ``?client=web|tv|mobile`` selects the target client
    surface (defaults to ``tv`` for consumption clients; ``web`` includes tool
    modules such as ``train``).
    """
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401
    client_type = (request.args.get('client') or 'tv').strip().lower()
    if client_type not in ('web', 'tv', 'mobile'):
        client_type = 'tv'
    return jsonify({
        'ok': True,
        'ready': bool(getattr(current_app, 'extensions_initialized', False)),
        'modules': _get_client_modules(current_app, user, client_type=client_type),
    })


@api_v1_bp.route('/modules/<module_name>/schema', methods=['GET'], endpoint='module_schema')
def module_schema(module_name: str):
    """Return the full declarative UI schema for a single allowed module."""
    _user, err = _check_module_access(module_name, allow_tools=True)
    if err is not None:
        return err
    schema = get_module_ui_schema(current_app, module_name)
    return jsonify({'ok': True, 'schema': schema})


@api_v1_bp.route('/modules/<module_name>/folders', methods=['GET'], endpoint='module_folders')
def module_folders(module_name: str):
    """Return the per-user folder tree for *module_name*."""
    _user, err = _check_module_access(module_name)
    if err is not None:
        return err

    get_folders_fn, _gl = _get_module_handlers(current_app, module_name)
    if get_folders_fn is None:
        return jsonify({
            'ok': False,
            'ready': False,
            'error': f"Module '{module_name}' is still initializing.",
        }), 503

    path = request.args.get('path', '')
    res = get_folders_fn({'path': path}) or {}
    return jsonify({
        'ok': True,
        'module': module_name,
        'folder_path': res.get('folder_path', path),
        'folders': res.get('folders') or {},
    })


@api_v1_bp.route('/modules/<module_name>/files', methods=['GET'], endpoint='module_files')
def module_files(module_name: str):
    """Search, filter, sort, and paginate items inside *module_name*."""
    _user, err = _check_module_access(module_name)
    if err is not None:
        return err

    path = request.args.get('path', '')
    text_query = request.args.get('text_query', '')
    mode = request.args.get('mode', 'file-name') or 'file-name'
    order = request.args.get('order', 'most-relevant') or 'most-relevant'
    media_type = request.args.get('media_type', 'all') or 'all'

    try:
        page = max(1, int(request.args.get('page', '1')))
    except ValueError:
        page = 1
    try:
        limit = min(60, max(1, int(request.args.get('limit', '24'))))
    except ValueError:
        limit = 24
    try:
        temperature = max(0.0, min(5.0, float(request.args.get('temperature', '0'))))
    except ValueError:
        temperature = 0.0

    raw_seed = request.args.get('seed')
    try:
        seed = int(raw_seed) if raw_seed not in (None, '') else None
    except ValueError:
        seed = None

    data = _query_module_files(
        current_app,
        module_name,
        path=path,
        page=page,
        limit=limit,
        text_query=text_query,
        mode=mode,
        order=order,
        temperature=temperature,
        seed=seed,
        media_type=media_type,
    )
    status = 200 if data.get('ok') else (503 if data.get('ready') is False else 400)
    return jsonify(data), status


@api_v1_bp.route('/home', methods=['GET'], endpoint='home_feed')
def home_feed():
    """Return YouTube-TV-style horizontal recommendation shelves across the
    signed-in user's allowed modules, ordered canonically:
    ``Files -> Images -> Music -> Text -> Videos -> External modules``.
    """
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401

    try:
        per_shelf = min(20, max(4, int(request.args.get('limit', '12'))))
    except ValueError:
        per_shelf = 12

    modules = _get_client_modules(current_app, user, client_type='tv')
    shelves = []

    shelf_titles = {
        'files': ('Recommended in Files', 'recommendation', 0.2),
        'images': ('Top-Rated Images', 'rating', 0.2),
        'music': ('Recommended Music', 'recommendation', 0.2),
        'text': ('Top Notes & Text', 'rating', 0.0),
        'videos': ('Recommended Videos', 'recommendation', 0.2),
        'YouTube': ('Recommended on YouTube', 'recommendation', 0.2),
        'WebSearch': ('Recommended Reading', 'recommendation', 0.2),
    }

    for mod in modules:
        if not mod.get('ready'):
            continue
        mod_name = mod['name']
        default_kw = mod.get('default_sort') or ('recommendation' if 'recommendation' in (mod.get('keywords') or ()) else 'rating')
        title, query_kw, temp = shelf_titles.get(
            mod_name,
            (f"Recommended in {mod.get('title') or module_title(mod_name)}", default_kw, 0.2 if default_kw == 'recommendation' else 0.0),
        )
        try:
            res = _query_module_files(
                current_app,
                mod_name,
                path='',
                page=1,
                limit=per_shelf,
                text_query=query_kw,
                mode='file-name',
                order='most-relevant',
                temperature=temp,
            )
            if res.get('ok') and res.get('items'):
                shelves.append({
                    'id': f'{mod_name}:{query_kw}',
                    'module': mod_name,
                    'title': title,
                    'query': query_kw,
                    'temperature': temp,
                    'total_files': res.get('total_files', len(res['items'])),
                    'items': res['items'],
                })
            elif query_kw:
                # Fresh installs with zero rated items yet: fall back to browsing all items
                fallback = _query_module_files(
                    current_app,
                    mod_name,
                    path='',
                    page=1,
                    limit=per_shelf,
                    text_query='',
                    mode='file-name',
                    order='most-relevant',
                    temperature=0.0,
                )
                if fallback.get('ok') and fallback.get('items'):
                    shelves.append({
                        'id': f'{mod_name}:browse',
                        'module': mod_name,
                        'title': mod.get('title') or module_title(mod_name),
                        'query': '',
                        'temperature': 0.0,
                        'total_files': fallback.get('total_files', len(fallback['items'])),
                        'items': fallback['items'],
                    })
        except Exception as exc:
            print(f"[API v1][home] Skipping shelf {mod_name}/{query_kw}: {exc}")

    return jsonify({
        'ok': True,
        'ready': bool(getattr(current_app, 'extensions_initialized', False)),
        'modules': modules,
        'shelves': shelves,
    })
