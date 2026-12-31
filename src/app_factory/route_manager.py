import os
import markdown
from pathlib import Path
from flask import render_template, send_from_directory, abort, send_file, request, jsonify
from markdown.extensions.codehilite import CodeHiliteExtension
from pymdownx.arithmatex import ArithmatexExtension
from .extension_manager import ExtensionManager
from .security_manager import SecurityManager
from src.module_ui_schema import module_title, split_nav_modules
from src.user_context import get_allowed_module_names, get_current_user

import mimetypes
import fs
from fs.path import basename
from anagnorisis_core.storage.file_paths import (
    PathTraversalError,
    redact_url_credentials,
    resolve_subpath,
)

class FSFileWrapper:
    """
    Wraps a PyFilesystem2 file object to ensure both the file stream
    and the parent filesystem connection are closed cleanly when Flask
    finishes streaming the response.

    Exposes the stream's size and a fully seekable interface so Flask/Werkzeug
    can honor HTTP Range requests (audio scrubbing/seeking) and emit correct
    206 Partial Content responses.
    """
    def __init__(self, my_fs, file_obj, size=None):
        self.my_fs = my_fs
        self.file_obj = file_obj
        self.size = size  # total file size in bytes (from FS Info), or None if unknown

    def read(self, *args, **kwargs):
        return self.file_obj.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        # PyFilesystem2 file objects support the standard 2-arg seek(offset, whence),
        # which Werkzeug relies on (e.g. seek(0, 2) to measure length).
        return self.file_obj.seek(*args, **kwargs)

    def tell(self):
        return self.file_obj.tell()

    def seekable(self):
        # Crucial for Flask/Werkzeug to support range requests (seeking/scrubbing in players)
        return True

    def close(self):
        try:
            self.file_obj.close()
        except Exception:
            pass
        try:
            self.my_fs.close()
        except Exception:
            pass

class RouteManager:
    """Manages Static Routing, the Wiki structure, and Secure Mounted File Access."""
    
    @classmethod
    def init_app(cls, app):
        extension_names = ExtensionManager.get_extension_names(app.root_folder)
        app.extension_names = list(extension_names)
        
        # Canonical nav ordering comes from src/module_ui_schema.py:
        #   1. Core content: files -> images -> music -> text -> videos
        #   2. External modules (alphabetical)
        #   3. Management tools (train)
        markdown_extensions = [
            'tables',
            ArithmatexExtension(generic=True, preview=False, smart_dollar=False),
            'fenced_code', 
            'codehilite',
            'nl2br',
        ]

        @app.template_filter('module_title')
        def module_title_filter(name: str) -> str:
            """Convert a module name like 'web_search' to 'WebSearch'."""
            return module_title(name)

        @app.context_processor
        def inject_nav_pages():
            """Make user-scoped nav pages and user capabilities available in every template."""
            user = get_current_user()
            allowed_names = get_allowed_module_names(app, user, extension_names)
            core_pages, extra_pages, tool_pages = split_nav_modules(allowed_names)
            return dict(
                core_pages=core_pages,
                extra_pages=extra_pages,
                tool_pages=tool_pages,
                current_user=user,
                is_admin=bool(user and getattr(user, 'is_admin', False)),
                can_write_files=bool(user and getattr(user, 'can_write_files', False)),
                can_edit_meta=bool(user and getattr(user, 'can_edit_meta', False)),
                can_view_task_manager=bool(user and getattr(user, 'can_view_task_manager', False)),
                can_view_logs=bool(user and getattr(user, 'can_view_logs', False)),
            )

        # ---- LOOPBACK-ONLY OPERATIONAL STATUS (HEALTH + IDLE CHECK) ----
        # Important task name prefixes that should finish before an automated
        # update restarts the container (even if still queued behind another task).
        IMPORTANT_TASK_KEYWORDS = (
            'train:', 'migrate', 'copy ratings', 'import', 'crawl', 'recrawl', 'add ', 'restore',
        )

        @app.route('/internal/status', methods=['GET'])
        def internal_status():
            """Loopback-only JSON health & idle probe for scripts/auto_update.sh.

            Strictly restricted to direct localhost connections (never reachable
            from LAN or through a reverse proxy) and exposes no user data, file
            paths, or credentials.
            """
            peer = request.environ.get('REMOTE_ADDR', '')
            if peer not in ('127.0.0.1', '::1') or any(
                h in request.headers for h in ('X-Forwarded-For', 'X-Real-IP', 'Forwarded')
            ):
                abort(403)

            ready = bool(getattr(app, 'extensions_initialized', False))
            busy_reasons = []
            active_task_name = None
            queued_important = []
            queued_count = 0

            task_manager = getattr(app, 'task_manager', None)
            if task_manager is not None:
                try:
                    tm_state = task_manager.get_state() or {}
                except Exception:
                    tm_state = {}
                active = tm_state.get('active')
                if active:
                    active_task_name = active.get('name') or 'background task'
                    busy_reasons.append(f"active_task: {active_task_name}")
                queued = tm_state.get('queued') or []
                queued_count = len(queued)
                for q in queued:
                    qname = (q.get('name') or '') if isinstance(q, dict) else ''
                    if any(kw in qname.lower() for kw in IMPORTANT_TASK_KEYWORDS):
                        queued_important.append(qname)
                if queued_important:
                    busy_reasons.append(f"queued_important_tasks: {', '.join(queued_important)}")

            # Check for active FFmpeg HLS video streams so updates do not cut off playback
            active_streams = 0
            videos_mod = getattr(app, 'registered_modules', {}).get('videos')
            if videos_mod is not None:
                transcodings = getattr(videos_mod, 'active_transcodings', None)
                if isinstance(transcodings, dict):
                    active_streams = len(transcodings)
            if active_streams > 0:
                busy_reasons.append(f"active_video_streams: {active_streams}")

            return jsonify({
                'ok': True,
                'ready': ready,
                'busy': bool(busy_reasons),
                'busy_reasons': busy_reasons,
                'active_task': active_task_name,
                'queued_important_tasks': queued_important,
                'queued_count': queued_count,
                'active_video_streams': active_streams,
            })

        # ---- WIKI PAGE FUNCTIONALITY ----
        @app.route('/')
        def index():
            readme_path = os.path.join(app.root_folder, 'README.md')
            with open(readme_path, 'r') as file:
                markdown_text = file.read()
                html = markdown.markdown(markdown_text, extensions=markdown_extensions)
            return render_template('wiki.html', content=html, cfg=app.cfg, pages=extension_names, current_page='wiki')

        ALLOWED_MODULE_ASSET_EXTS = frozenset({
            '.js', '.mjs', '.css', '.map',
            '.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp',
            '.woff', '.woff2', '.ttf',
        })

        # Active web/script file types served from /files/ must download as
        # attachments with a sandbox CSP so they can never execute JS in our origin.
        ACTIVE_WEB_EXTS = frozenset({
            '.html', '.htm', '.xhtml', '.svg', '.svgz', '.xml', '.js', '.mjs', '.swf',
        })

        @app.route('/wiki/<page_name>')
        def page_wiki(page_name):
            wiki_dir = os.path.join(app.root_folder, 'wiki')
            html = '<p>Page not found</p>'
            if page_name.lower().endswith('.md'):
                try:
                    file_path = resolve_subpath(wiki_dir, page_name)
                    if file_path.is_file():
                        with open(file_path, 'r', encoding='utf-8') as file:
                            markdown_text = file.read()
                            html = markdown.markdown(markdown_text, extensions=markdown_extensions)
                except PathTraversalError:
                    abort(403)
            return render_template('wiki.html', content=html, cfg=app.cfg, pages=extension_names, current_page='wiki')

        # ---- SERVING DESKTOP WEBAPP JS FROM clients/webapp/js/ ----
        @app.route('/webapp/js/<path:filename>')
        @app.auth_decorator
        def webapp_js_static(filename):
            parts = [p for p in filename.replace('\\', '/').split('/') if p]
            if any(p.startswith('.') for p in parts):
                abort(403)
            _, ext = os.path.splitext(filename.lower())
            if ext not in ALLOWED_MODULE_ASSET_EXTS:
                abort(403)
            return send_from_directory(
                os.path.join(app.root_folder, 'clients', 'webapp', 'js'),
                filename,
            )

        # ---- SERVING LEGACY FRONTEND ASSETS FROM MODULES FOLDER ----
        # Kept strictly for backward compatibility with third-party modules that
        # have not migrated to declarative UI schemas yet. Top-level shared
        # component imports (e.g. /modules/SearchBarComponent.js) fall back
        # transparently to clients/webapp/js/components/.
        @app.route('/modules/<path:filename>')
        @app.auth_decorator
        def custom_static(filename):
            # Only serve browser assets (never Python source files or YAML configs)
            parts = [p for p in filename.replace('\\', '/').split('/') if p]
            if any(p.startswith('.') for p in parts):
                abort(403)
            _, ext = os.path.splitext(filename.lower())
            if ext not in ALLOWED_MODULE_ASSET_EXTS:
                abort(403)
            modules_root = os.path.join(app.root_folder, 'modules')
            if len(parts) == 1 and not os.path.isfile(os.path.join(modules_root, filename)):
                compat_dir = os.path.join(app.root_folder, 'clients', 'webapp', 'js', 'components')
                if os.path.isfile(os.path.join(compat_dir, filename)):
                    return send_from_directory(compat_dir, filename)
            return send_from_directory(modules_root, filename)

        # ---------------- SERVING FILES FROM MNT WITH SECURITY CHECKS ----------------
        #
        # Single point of access for web clients reading mounted files:
        #   * Files inside '/mnt/media' (or configured remote servers) — allowed,
        #     excluding dotfiles, hidden directories (.git, .env, .ssh), and symlinks
        #     pointing outside the root.
        #   * Files inside '/mnt/project_config/modules' — strictly limited to sidecar
        #     files (.link, .preview.jpg, .preview.png, .meta) so DB files, cookies,
        #     and configs are never served over HTTP.
        # All path checks run in SecurityManager.authorize_path() BEFORE fs.open_fs().

        @app.route('/files/<path:filename>')
        def serve_any_file(filename):
            # 1. Authorize and canonicalize BEFORE opening any filesystem
            #    (defeats SSRF via VFS openers, symlink escapes, hidden dirs,
            #    and 404-vs-403 existence oracles).
            try:
                authz = SecurityManager.authorize_path(
                    app,
                    filename,
                    allow_module_sidecars=True,
                )
            except PathTraversalError as exc:
                print(f"[SECURITY WARNING] Unauthorized /files/ access blocked: {exc}")
                abort(403)

            base_url = authz.base_url
            clean_path_in_fs = authz.path_in_fs

            # 2. Open the authorized filesystem and verify the resource exists and is a file
            try:
                my_fs = fs.open_fs(base_url)
                info = my_fs.getinfo(clean_path_in_fs, namespaces=['details'])
            except fs.errors.ResourceNotFound:
                try:
                    my_fs.close()
                except Exception:
                    pass
                print(f"[SECURITY WARNING] Attempt to access non-existent file: {redact_url_credentials(filename)}")
                abort(404)
            except Exception as e:
                print(f"[WARNING] Unexpected error while opening filesystem for: {redact_url_credentials(filename)}. Error: {e}")
                abort(400)

            if not info.is_file:
                my_fs.close()
                print(f"[SECURITY WARNING] Attempt to access a non-file path: {redact_url_credentials(filename)}")
                abort(404)

            # 3. Serve the file with HTTP Range support (audio seeking/scrubbing).
            #    Werkzeug's send_file only auto-detects size for real paths / BytesIO — for a
            #    stream object it passes complete_length=None to make_conditional, so Range
            #    requests are silently ignored and the browser can't seek. We fix that by
            #    re-running make_conditional with the known size (from the FS Info), which lets
            #    Werkzeug parse the Range header, emit 206 + Content-Range + Accept-Ranges,
            #    and wrap the stream so it seeks to the requested offset.
            #    Active web/script types (.html, .svg, .js, .xml) are forced to download
            #    with a sandbox CSP so they can never execute JS inside our origin.
            file_name = basename(clean_path_in_fs)
            _, ext = os.path.splitext(file_name.lower())
            is_active_web = ext in ACTIVE_WEB_EXTS
            force_download = is_active_web or request.args.get('download') == '1'

            try:
                f = my_fs.open(clean_path_in_fs, 'rb')
                wrapper = FSFileWrapper(my_fs, f, size=info.size)
                mimetype, _ = mimetypes.guess_type(file_name)
                last_modified = info.modified if hasattr(info, 'modified') else None

                rv = send_file(
                    wrapper,
                    download_name=file_name,
                    mimetype=mimetype,
                    last_modified=last_modified,
                    as_attachment=force_download,
                )
                rv.headers['X-Content-Type-Options'] = 'nosniff'
                if is_active_web:
                    rv.headers['Content-Security-Policy'] = 'sandbox'
                # size is mandatory for Range processing; re-run conditional handling with it.
                if info.size:
                    rv.make_conditional(request, accept_ranges=True, complete_length=info.size)
                return rv
            except Exception as e:
                my_fs.close()
                print(f"[ERROR] Failed to serve file stream: {e}")
                abort(500)