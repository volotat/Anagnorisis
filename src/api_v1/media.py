"""src/api_v1/media.py — Streaming, thumbnails, HLS, text reader, ratings, and tracking."""
from __future__ import annotations

import hashlib
import io
import mimetypes
import os
from urllib.parse import quote

import fs
from flask import Response, abort, current_app, g, jsonify, request, send_file
from omegaconf import OmegaConf
from PIL import Image, ImageOps

from anagnorisis_core.storage.file_paths import (
    PathTraversalError,
    authorize_vfs_path,
    resolve_subpath,
)
from src.app_factory.event_manager import EventManager
from src.app_factory.route_manager import FSFileWrapper
from src.app_factory.security_manager import SecurityManager
from src.user_context import get_current_user, get_user_allowed_roots
from . import api_v1_bp


# Active web/script file types must never execute inline in a browser.
_ACTIVE_WEB_EXTS = frozenset({
    '.html', '.htm', '.xhtml', '.svg', '.svgz', '.xml', '.js', '.mjs', '.swf',
})

_MAX_TEXT_READ_BYTES = 512 * 1024  # 512 KiB safety cap for TV text/markdown reader


def _get_thumb_cache_dir(app) -> str:
    cache_root = OmegaConf.select(app.cfg, 'main.cache_path', default='/mnt/project_config/cache')
    thumb_dir = os.path.join(cache_root, 'api_thumbs')
    os.makedirs(thumb_dir, exist_ok=True)
    return thumb_dir


def _authorize_youtube_preview(app, rel_path: str) -> str:
    """Resolve and authorize a YouTube ``.preview.jpg`` / ``.preview.png`` relative path."""
    user = get_current_user()
    if user is None:
        raise PathTraversalError("Unauthorized")
    if not rel_path or not rel_path.lower().endswith(('.preview.jpg', '.preview.png')):
        raise PathTraversalError("Only preview images are allowed")
    storage_dir = OmegaConf.select(
        app.cfg, 'YouTube.storage_directory', default='/mnt/project_config/modules/YouTube'
    )
    resolved = str(resolve_subpath(storage_dir, rel_path))
    if not getattr(user, 'is_admin', False):
        roots = get_user_allowed_roots(app, user, module_scope='YouTube', local_only=True, include_module_roots=True)
        authorize_vfs_path('osfs://' + os.path.abspath(resolved), roots, allow_hidden=False, require_local=True)
    return resolved


@api_v1_bp.route('/media/thumb', methods=['GET'], endpoint='media_thumb')
def media_thumb():
    """Return a resized JPEG thumbnail (default max width 480px) so Samsung TVs
    and mobile apps never run out of RAM decoding full-resolution photos.
    """
    try:
        max_w = min(1280, max(64, int(request.args.get('w', '480'))))
    except ValueError:
        max_w = 480

    module_name = (request.args.get('module') or '').strip()
    raw_path = (request.args.get('path') or '').strip()
    rel_path = (request.args.get('rel') or '').strip()

    local_source = None
    temp_file = None
    stat_sig = ''

    try:
        if module_name == 'YouTube' and rel_path:
            local_source = _authorize_youtube_preview(current_app, rel_path)
            if not os.path.isfile(local_source):
                abort(404)
            st = os.stat(local_source)
            stat_sig = f"yt:{local_source}:{st.st_size}:{st.st_mtime_ns}:{max_w}"
        elif raw_path:
            authz = SecurityManager.authorize_path(
                current_app, raw_path, allow_module_sidecars=True
            )
            if authz.local_path and os.path.isfile(authz.local_path):
                local_source = authz.local_path
                st = os.stat(local_source)
                stat_sig = f"local:{authz.normalized_url}:{st.st_size}:{st.st_mtime_ns}:{max_w}"
            else:
                # Remote VFS image: open via PyFilesystem2
                my_fs = fs.open_fs(authz.base_url)
                try:
                    info = my_fs.getinfo(authz.path_in_fs, namespaces=['details'])
                    if not info.is_file:
                        abort(404)
                    stat_sig = f"remote:{authz.normalized_url}:{info.size}:{info.modified}:{max_w}"
                    cache_file = os.path.join(
                        _get_thumb_cache_dir(current_app),
                        hashlib.sha256(stat_sig.encode('utf-8')).hexdigest() + '.jpg',
                    )
                    if os.path.isfile(cache_file):
                        resp = send_file(cache_file, mimetype='image/jpeg', conditional=True)
                        resp.headers['Cache-Control'] = 'private, max-age=86400'
                        return resp
                    with my_fs.open(authz.path_in_fs, 'rb') as fh:
                        raw_bytes = fh.read()
                finally:
                    try:
                        my_fs.close()
                    except Exception:
                        pass
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img = ImageOps.exif_transpose(img).convert('RGB')
                    img.thumbnail((max_w, max_w), Image.Resampling.LANCZOS)
                    img.save(cache_file, format='JPEG', quality=82, optimize=True)
                resp = send_file(cache_file, mimetype='image/jpeg', conditional=True)
                resp.headers['Cache-Control'] = 'private, max-age=86400'
                return resp
        else:
            return jsonify({'ok': False, 'error': 'path is required'}), 400
    except PathTraversalError:
        abort(403)
    except fs.errors.ResourceNotFound:
        abort(404)

    cache_file = os.path.join(
        _get_thumb_cache_dir(current_app),
        hashlib.sha256(stat_sig.encode('utf-8')).hexdigest() + '.jpg',
    )
    if not os.path.isfile(cache_file):
        try:
            with Image.open(local_source) as img:
                img = ImageOps.exif_transpose(img).convert('RGB')
                img.thumbnail((max_w, max_w), Image.Resampling.LANCZOS)
                tmp_path = f"{cache_file}.{os.getpid()}.tmp"
                img.save(tmp_path, format='JPEG', quality=82, optimize=True)
                os.replace(tmp_path, cache_file)
        except Exception as exc:
            print(f"[API v1][thumb] Failed to render thumbnail for {local_source}: {exc}")
            abort(404)

    resp = send_file(cache_file, mimetype='image/jpeg', conditional=True)
    resp.headers['Cache-Control'] = 'private, max-age=86400'
    return resp


@api_v1_bp.route('/media/stream', methods=['GET', 'HEAD'], endpoint='media_stream')
def media_stream():
    """Direct Range-capable streaming for videos, audio, and images."""
    raw_path = (request.args.get('path') or '').strip()
    if not raw_path:
        return jsonify({'ok': False, 'error': 'path is required'}), 400

    try:
        authz = SecurityManager.authorize_path(
            current_app, raw_path, allow_module_sidecars=True
        )
    except PathTraversalError:
        abort(403)

    my_fs = None
    try:
        my_fs = fs.open_fs(authz.base_url)
        info = my_fs.getinfo(authz.path_in_fs, namespaces=['details'])
        if not info.is_file:
            my_fs.close()
            abort(404)
        file_obj = my_fs.open(authz.path_in_fs, 'rb')
    except fs.errors.ResourceNotFound:
        if my_fs is not None:
            try:
                my_fs.close()
            except Exception:
                pass
        abort(404)
    except Exception:
        if my_fs is not None:
            try:
                my_fs.close()
            except Exception:
                pass
        abort(400)

    filename = os.path.basename(authz.path_in_fs)
    _, ext = os.path.splitext(filename.lower())
    mime_type, _ = mimetypes.guess_type(filename)
    force_download = (ext in _ACTIVE_WEB_EXTS) or (request.args.get('download') == '1')

    wrapped = FSFileWrapper(my_fs, file_obj, size=info.size)
    last_modified = info.modified if hasattr(info, 'modified') else None
    resp = send_file(
        wrapped,
        mimetype=mime_type or 'application/octet-stream',
        as_attachment=force_download,
        download_name=filename,
        last_modified=last_modified,
    )
    if ext in _ACTIVE_WEB_EXTS:
        resp.headers['Content-Security-Policy'] = "default-src 'none'; sandbox"
    # Werkzeug requires complete_length on custom file wrappers to emit 206 Partial Content
    # (essential for video and audio seeking/scrubbing on Samsung TV & mobile players).
    if info.size:
        resp.make_conditional(request, accept_ranges=True, complete_length=info.size)
    return resp


@api_v1_bp.route('/media/hls/start', methods=['POST'], endpoint='media_hls_start')
def media_hls_start():
    """Start an on-demand FFmpeg HLS transcode via VideoModuleServer."""
    payload = request.get_json(silent=True) or {}
    file_path = (payload.get('file_path') or '').strip()
    if not file_path:
        return jsonify({'ok': False, 'error': 'file_path is required'}), 400

    videos_mod = (getattr(current_app, 'registered_modules', {}) or {}).get('videos')
    if videos_mod is None:
        return jsonify({'ok': False, 'error': 'Videos module is not ready.'}), 503

    res = videos_mod.handle_start_streaming(file_path)
    if not isinstance(res, dict) or res.get('error'):
        err = (res or {}).get('error', 'Failed to start stream')
        code = 403 if 'Forbidden' in str(err) else 400
        return jsonify({'ok': False, 'error': err}), code

    stream_id = res['stream_id']
    return jsonify({
        'ok': True,
        'stream_id': stream_id,
        'stream_url': f'/api/v1/media/hls/{stream_id}/master.m3u8',
    })


@api_v1_bp.route('/media/hls/stop', methods=['POST'], endpoint='media_hls_stop')
def media_hls_stop():
    """Stop an active FFmpeg HLS transcode and free resources."""
    payload = request.get_json(silent=True) or {}
    stream_id = (payload.get('stream_id') or '').strip()
    if not stream_id:
        return jsonify({'ok': False, 'error': 'stream_id is required'}), 400

    videos_mod = (getattr(current_app, 'registered_modules', {}) or {}).get('videos')
    if videos_mod is None:
        return jsonify({'ok': False, 'error': 'Videos module is not ready.'}), 503

    res = videos_mod.handle_stop_streaming(stream_id)
    return jsonify({'ok': True, 'result': res})


@api_v1_bp.route('/media/hls/<stream_id>/<filename>', methods=['GET'], endpoint='media_hls_serve')
def media_hls_serve(stream_id: str, filename: str):
    """Serve HLS playlist or segment files.

    When accessed with ``?api_key=<token>`` (native Tizen AVPlay / Safari /
    iOS AVPlayer), rewrites relative ``.ts`` entries in ``master.m3u8`` to
    propagate ``?api_key=<token>`` so the player can fetch segments without
    custom headers.
    """
    videos_mod = (getattr(current_app, 'registered_modules', {}) or {}).get('videos')
    if videos_mod is None:
        abort(503)

    if filename == 'master.m3u8':
        result = videos_mod._stream_video(stream_id)
        api_key = request.args.get('api_key', '').strip()
        if api_key and isinstance(result, Response) and result.status_code == 200:
            body = result.get_data(as_text=True)
            rewritten_lines = []
            for line in body.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith('#') and '?' not in stripped:
                    rewritten_lines.append(f"{stripped}?api_key={quote(api_key, safe='')}")
                else:
                    rewritten_lines.append(line)
            return Response(
                '\n'.join(rewritten_lines) + '\n',
                status=200,
                mimetype='application/vnd.apple.mpegurl',
            )
        return result

    return videos_mod._stream_segment(stream_id, filename)


@api_v1_bp.route('/media/youtube/stream', methods=['POST'], endpoint='media_youtube_stream')
def media_youtube_stream():
    """Resolve a playable stream proxy URL for a YouTube module video."""
    payload = request.get_json(silent=True) or {}
    youtube_id = (payload.get('youtube_id') or '').strip()
    quality = (payload.get('quality') or '1080').strip()

    handler = (getattr(current_app, 'socketio_handlers', {}) or {}).get('emit_youtube_page_get_stream_url')
    if handler is None:
        return jsonify({'ok': False, 'error': 'YouTube module is not installed or not ready.'}), 503

    res = handler({'youtube_id': youtube_id, 'quality': quality}) or {}
    if res.get('error'):
        code = 403 if res.get('error') == 'Forbidden' or res.get('needs_cookies') else 400
        return jsonify({'ok': False, **res}), code

    return jsonify({'ok': True, 'stream_url': res.get('url'), 'youtube_id': youtube_id, 'quality': quality})


@api_v1_bp.route('/media/content', methods=['GET'], endpoint='media_content')
def media_content():
    """Read-only text/markdown content viewer for Text, Files, and WebSearch modules."""
    module_name = (request.args.get('module') or 'text').strip()
    file_path = (request.args.get('path') or '').strip()
    if not file_path:
        return jsonify({'ok': False, 'error': 'path is required'}), 400

    # WebSearch module reads markdown bodies from its own storage_dir
    if module_name == 'WebSearch':
        handler = (getattr(current_app, 'socketio_handlers', {}) or {}).get('emit_WebSearch_get_page_content')
        if handler is None:
            return jsonify({'ok': False, 'error': 'WebSearch module is not ready.'}), 503
        res = handler({'file_path': file_path}) or {}
        if res.get('error'):
            code = 403 if res['error'] == 'Forbidden' else 404
            return jsonify({'ok': False, 'error': res['error']}), code
        return jsonify({
            'ok': True,
            'file_path': file_path,
            'title': res.get('title') or os.path.basename(file_path),
            'url': res.get('url') or None,
            'content': (res.get('content') or '')[:_MAX_TEXT_READ_BYTES],
            'is_markdown': True,
        })

    # Standard VFS text/markdown read (strictly authorized per user)
    try:
        authz = SecurityManager.authorize_path(
            current_app, file_path, allow_module_sidecars=True
        )
    except PathTraversalError:
        return jsonify({'ok': False, 'error': 'Forbidden'}), 403

    my_fs = None
    try:
        my_fs = fs.open_fs(authz.base_url)
        info = my_fs.getinfo(authz.path_in_fs, namespaces=['details'])
        if not info.is_file:
            return jsonify({'ok': False, 'error': 'File not found'}), 404
        with my_fs.open(authz.path_in_fs, 'rb') as fh:
            raw = fh.read(_MAX_TEXT_READ_BYTES + 1)
    except fs.errors.ResourceNotFound:
        return jsonify({'ok': False, 'error': 'File not found'}), 404
    except Exception as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400
    finally:
        if my_fs is not None:
            try:
                my_fs.close()
            except Exception:
                pass

    truncated = len(raw) > _MAX_TEXT_READ_BYTES
    text_content = raw[:_MAX_TEXT_READ_BYTES].decode('utf-8', errors='replace')
    filename = os.path.basename(authz.path_in_fs)
    ext = os.path.splitext(filename.lower())[1]
    return jsonify({
        'ok': True,
        'file_path': authz.normalized_url,
        'title': filename,
        'content': text_content,
        'truncated': truncated,
        'is_markdown': ext in ('.md', '.markdown'),
    })


@api_v1_bp.route('/media/rate', methods=['POST'], endpoint='media_rate')
def media_rate():
    """Set a 0-10 personal rating on any media item (DB + portable MemorySystem)."""
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401

    payload = request.get_json(silent=True) or {}
    module_name = (payload.get('module') or '').strip()
    file_path = (payload.get('file_path') or '').strip()
    rating = payload.get('rating')
    file_hash = payload.get('hash')

    if module_name == 'YouTube':
        handler = (getattr(current_app, 'socketio_handlers', {}) or {}).get('emit_youtube_page_set_rating')
        if handler is None:
            return jsonify({'ok': False, 'error': 'YouTube module is not ready.'}), 503
        res = handler({'file_path': file_path, 'rating': rating, 'hash': file_hash}) or {}
        if res.get('error'):
            return jsonify({'ok': False, 'error': res['error']}), (403 if res['error'] == 'Forbidden' else 400)
        return jsonify({'ok': True, 'rating': float(rating), 'record': res})

    if module_name == 'WebSearch':
        handler = (getattr(current_app, 'socketio_handlers', {}) or {}).get('emit_WebSearch_set_rating')
        if handler is None:
            return jsonify({'ok': False, 'error': 'WebSearch module is not ready.'}), 503
        res = handler({'file_path': file_path, 'rating': rating, 'hash': file_hash}) or {}
        if res.get('error'):
            return jsonify({'ok': False, 'error': res['error']}), (403 if res['error'] == 'Forbidden' else 400)
        return jsonify({'ok': True, 'rating': float(rating), 'record': res})

    res = EventManager.rate_file(current_app, user, file_path, rating)
    if res.get('error'):
        code = 403 if res['error'] == 'Forbidden' else 400
        return jsonify({'ok': False, 'error': res['error']}), code
    return jsonify(res)


@api_v1_bp.route('/media/track', methods=['POST'], endpoint='media_track')
def media_track():
    """Record playback/view activity so TV consumption improves recommendations."""
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401

    payload = request.get_json(silent=True) or {}
    module_name = (payload.get('module') or '').strip()
    event = (payload.get('event') or '').strip()
    file_path = (payload.get('file_path') or '').strip()

    registered = getattr(current_app, 'registered_modules', {}) or {}
    handlers = getattr(current_app, 'socketio_handlers', {}) or {}

    if module_name == 'videos' and event == 'play':
        mod = registered.get('videos')
        if mod is not None and file_path:
            res = mod.handle_video_start_playing({'file_path': file_path})
            if isinstance(res, dict) and res.get('error'):
                return jsonify({'ok': False, 'error': res['error']}), 403
        return jsonify({'ok': True})

    if module_name == 'music':
        mod = registered.get('music')
        if mod is not None and file_path:
            if event == 'play':
                res = mod.handle_song_start_playing({'file_path': file_path})
                if isinstance(res, dict) and res.get('error'):
                    return jsonify({'ok': False, 'error': res['error']}), 403
            elif event == 'play_rate':
                play_rate = payload.get('play_rate', 0.0)
                res = mod.handle_set_play_rate({'file_path': file_path, 'play_rate': play_rate})
                if isinstance(res, dict) and res.get('error'):
                    return jsonify({'ok': False, 'error': res['error']}), 403
        return jsonify({'ok': True})

    if module_name == 'YouTube' and event == 'view':
        youtube_id = (payload.get('youtube_id') or '').strip()
        fn = handlers.get('emit_youtube_page_mark_viewed')
        if fn is not None and youtube_id:
            fn({'youtube_id': youtube_id})
        return jsonify({'ok': True})

    if module_name == 'WebSearch' and event == 'view':
        file_hash = (payload.get('hash') or '').strip()
        fn = handlers.get('emit_WebSearch_mark_viewed')
        if fn is not None and file_hash:
            fn({'hash': file_hash})
        return jsonify({'ok': True})

    return jsonify({'ok': True})
