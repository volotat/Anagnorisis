import inspect
import os
import secrets
from functools import wraps
from urllib.parse import unquote, urlsplit

from flask import Response, abort, g, redirect, request, session, url_for
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_login import LoginManager
from flask_socketio import ConnectionRefusedError, join_room
from flask_wtf.csrf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix

from anagnorisis_core.storage.file_paths import (
    AuthorizedPath,
    PathTraversalError,
    authorize_vfs_path,
)
from src.user_context import (
    get_current_user,
    get_project_config_dir,
    get_user_allowed_roots,
    normalize_root_url,
    set_request_user,
)
from src.user_manager import has_any_users, resolve_session


# ---------------------------------------------------------------------------
# Shared path-traversal detection helpers (used by BOTH HTTP and Socket.IO)
# ---------------------------------------------------------------------------

DANGEROUS_PATH_SUBSTRINGS = ('/etc/', '/proc/', '/sys/', '/root/')
DANGEROUS_EXACT_PATHS = frozenset({'/etc', '/proc', '/sys', '/root'})

# Dict keys inside Socket.IO payloads that carry free-form document contents
# (e.g. a user's markdown note mentioning "/etc/hosts" or "../diagram.png"),
# NOT filesystem paths. All other keys (file_path, path, target_folder, files,
# file_paths, text_query, etc.) are strictly checked.
NON_PATH_PAYLOAD_KEYS = frozenset({'text_content', 'metadata_content', 'content'})

# Socket.IO events whose bare string payload is raw data rather than a path.
NON_PATH_SOCKET_EVENTS = frozenset({'emit_import_database_csv'})

# Session cookie key holding the raw 256-bit server-side session token.
SESSION_TOKEN_KEY = '_anag_session_token'


def decode_path_value(value: str, max_rounds: int = 3) -> str:
    """URL-decode *value* iteratively (up to *max_rounds*) to defeat multi-encoding."""
    decoded = value
    for _ in range(max_rounds):
        next_val = unquote(decoded)
        if next_val == decoded:
            break
        decoded = next_val
    return decoded


def looks_like_path(s: str) -> bool:
    """Return True if *s* (or its URL-decoded form) contains a path separator."""
    decoded = decode_path_value(s)
    return ('/' in s) or ('\\' in s) or ('/' in decoded) or ('\\' in decoded)


def has_parent_segment(value: str) -> bool:
    """Return True if any path segment in *value* is exactly '..' after decoding."""
    v = decode_path_value(value).replace('\\', '/')
    parts = [p for p in v.split('/') if p]
    return any(p == '..' for p in parts)


def is_dangerous_path(value) -> bool:
    """Return True if *value* contains null bytes, sensitive system paths, or '..' traversal.

    Safe filenames such as '....flac' remain allowed because they contain no
    path separators and no exact '..' segment.
    """
    if not isinstance(value, str):
        return False

    v_dec = decode_path_value(value)

    # 1. Block null-byte injections (raw or encoded %00)
    if '\x00' in value or '\x00' in v_dec:
        return True

    v_norm = v_dec.replace('\\', '/').lower()

    # 2. Block references to sensitive OS directories
    if any(s in v_norm for s in DANGEROUS_PATH_SUBSTRINGS):
        return True
    if v_norm.rstrip('/') in DANGEROUS_EXACT_PATHS:
        return True

    # 3. Block parent-directory traversal ('..' segment or bare '..')
    if v_norm.strip() == '..':
        return True
    if looks_like_path(v_dec) and has_parent_segment(value):
        return True

    return False


def iter_payload_strings(obj, *, skip_keys=frozenset()):
    """Recursively yield every string inside nested dicts, lists, and tuples."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k in skip_keys:
                continue
            yield from iter_payload_strings(v, skip_keys=skip_keys)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from iter_payload_strings(item, skip_keys=skip_keys)


def find_dangerous_value(values):
    """Return the first value flagged by :func:`is_dangerous_path`, or None."""
    for value in values:
        if is_dangerous_path(value):
            return value
    return None


def is_safe_redirect_target(target: str | None) -> bool:
    """Allow only local relative paths for post-login ?next= redirects."""
    if not target or not isinstance(target, str):
        return False
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc:
        return False
    if not target.startswith('/') or target.startswith('//'):
        return False
    if '\\' in target:
        return False
    return True


def _wants_html_redirect() -> bool:
    """True when an unauthenticated HTTP request should redirect to /login or /setup."""
    if request.method != 'GET':
        return False
    if request.path.startswith(('/files/', '/youtube_files/', '/youtube_stream/', '/stream/', '/api/', '/socket.io')):
        return False
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return False
    accept = (request.headers.get('Accept') or '').lower()
    if 'application/json' in accept and 'text/html' not in accept:
        return False
    return True


# Read-only media/streaming endpoints where <video>/<audio>/<img>/Tizen AVPlay
# cannot attach custom Authorization headers and therefore pass ?api_key=<token>.
_MEDIA_API_KEY_PREFIXES = (
    '/api/v1/media/',
    '/files/',
    '/stream/',
    '/youtube_stream/',
    '/youtube_files/',
)

# Public /api/v1/ routes reachable without authentication (discovery + auth).
_PUBLIC_API_V1_PATHS = frozenset({
    '/api/v1/ping',
    '/api/v1/auth/login',
    '/api/v1/auth/device/start',
    '/api/v1/auth/device/poll',
})

# Paths where cross-origin TV/mobile clients (including Tizen file:// origin)
# may send Bearer-authenticated API or media requests (never cookies).
_CORS_API_PREFIXES = (
    '/api/v1/',
    '/files/',
    '/stream/',
    '/youtube_stream/',
    '/youtube_files/',
)


# ---------------------------------------------------------------------------
# WSGI Middleware guarding /socket.io BEFORE Engine.IO handles the request
# ---------------------------------------------------------------------------

class _SocketIOSecurityMiddleware:
    """Outer WSGI layer that runs BEFORE Flask-SocketIO's _SocketIOMiddleware.

    Flask-SocketIO intercepts /socket.io requests at the WSGI layer, so Flask's
    @app.before_request hooks never execute for Socket.IO polling or WebSocket
    upgrades. Wrapping app.wsgi_app *after* SocketIO(app) ensures unauthenticated
    or malicious /socket.io requests are rejected before Engine.IO ever allocates
    a session or upgrades the socket.
    """

    def __init__(self, wsgi_app, flask_app, socketio_path, *,
                 resolve_user_fn, unauthorized_response_fn):
        self._wsgi_app = wsgi_app
        self._flask_app = flask_app
        cleaned = '/' + socketio_path.strip('/')
        self._bare_path = cleaned
        self._prefix_path = cleaned + '/'
        self._resolve_user = resolve_user_fn
        self._unauthorized_response = unauthorized_response_fn

    def _is_socketio_path(self, path: str | None) -> bool:
        if not path:
            return False
        return path == self._bare_path or path.startswith(self._prefix_path)

    def __call__(self, environ, start_response):
        path = environ.get('PATH_INFO', '')
        method = environ.get('REQUEST_METHOD', 'GET').upper()

        if self._is_socketio_path(path):
            # Let Engine.IO handle CORS preflight OPTIONS (it still validates Origin
            # and never opens a session or invokes handlers on OPTIONS).
            if method != 'OPTIONS':
                with self._flask_app.request_context(environ):
                    # 1. Path-traversal check on URL path and query string
                    #    (Do NOT touch wsgi.input — Engine.IO needs the raw body.)
                    bad = find_dangerous_value([request.path, *request.args.values()])
                    if bad is not None:
                        print(f"[Security] Blocked dangerous Socket.IO request path/query: {bad}")
                        resp = Response("Forbidden: invalid path.", status=403)
                        return resp(environ, start_response)

                    # 2. Server-side session authentication check
                    user = self._resolve_user()
                    if user is None:
                        print(f"[Security] Blocked unauthenticated Socket.IO {method} request: {path}")
                        resp = self._unauthorized_response()
                        return resp(environ, start_response)

        return self._wsgi_app(environ, start_response)


# ---------------------------------------------------------------------------
# SecurityManager
# ---------------------------------------------------------------------------

class SecurityManager:
    """Manages multi-user session authentication, CSRF, rate limiting, CORS
    origin policy, per-user path authorization, and path-traversal guards across
    both Flask HTTP routes and Flask-SocketIO traffic.
    """

    @classmethod
    def resolve_secret_key(cls, configured_key: str | None) -> str:
        """Return the Flask SECRET_KEY.

        Priority:
          1. ANAGNORISIS_SECRET_KEY environment variable (if non-empty)
          2. Explicit ``main.flask_secret_key`` in config.yaml (if set and non-empty)
          3. A freshly generated 256-bit random key for this run
        """
        env_key = os.environ.get('ANAGNORISIS_SECRET_KEY', '').strip()
        if env_key:
            return env_key

        if configured_key is not None:
            candidate = str(configured_key).strip()
            if candidate:
                return candidate

        print("[Security] No flask_secret_key configured; generating a random per-run SECRET_KEY.")
        return secrets.token_hex(32)

    @classmethod
    def get_cors_allowed_origins(cls):
        """Return the Socket.IO ``cors_allowed_origins`` setting.

        Defaults to ``None``, which tells Engine.IO to enforce strict same-origin
        matching (only ``<scheme>://<Host>`` is accepted; cross-site pages are
        rejected with HTTP 400). Set ``ANAGNORISIS_CORS_ALLOWED_ORIGINS`` to a
        comma-separated list of origins if you explicitly need cross-origin access.
        """
        raw = os.environ.get('ANAGNORISIS_CORS_ALLOWED_ORIGINS', '').strip()
        if not raw:
            return None
        if raw == '*':
            print("[Security] WARNING: ANAGNORISIS_CORS_ALLOWED_ORIGINS='*' disables cross-origin protection!")
            return '*'
        origins = [o.strip() for o in raw.split(',') if o.strip()]
        return origins or None

    ALLOWED_MODULE_SIDECAR_SUFFIXES = ('.link', '.preview.jpg', '.preview.png', '.meta')

    @classmethod
    def get_allowed_roots(
        cls,
        app,
        *,
        user=None,
        module_scope: str | None = None,
        local_only: bool = False,
        include_module_roots: bool = False,
    ) -> list[str]:
        """Return all VFS roots the current (or supplied) user is allowed to access.

        - Admin: all configured global storage roots.
        - Regular user: ONLY folders explicitly granted in ``user_folder_permissions``.
        - Unauthenticated (``user is None``): ``[]`` (strict deny-by-default).
        """
        effective_user = user if user is not None else get_current_user()
        return get_user_allowed_roots(
            app,
            effective_user,
            module_scope=module_scope,
            local_only=local_only,
            include_module_roots=include_module_roots,
        )

    @classmethod
    def get_module_storage_root(cls, app) -> str:
        """Canonical VFS root for shared module storage (``project_config/modules/``)."""
        return normalize_root_url(os.path.join(get_project_config_dir(app), 'modules'))

    @classmethod
    def authorize_path(
        cls,
        app,
        raw_url: str,
        *,
        user=None,
        module_scope: str | None = None,
        require_local: bool = False,
        allow_module_sidecars: bool = False,
        allowed_suffixes: tuple[str, ...] | None = None,
        extra_roots: list[str] | None = None,
    ) -> AuthorizedPath:
        """Authorize *raw_url* against the current (or supplied) user's allowed roots.

        When *allow_module_sidecars* is True, sidecar files (``.link``,
        ``.preview.jpg``, ``.preview.png``, ``.meta``) under
        ``project_config/modules/`` are permitted for Admins, and for non-admin
        users ONLY within the shared module subfolders explicitly granted to them.
        """
        effective_user = user if user is not None else get_current_user()
        roots = cls.get_allowed_roots(
            app,
            user=effective_user,
            module_scope=module_scope,
            local_only=require_local,
            include_module_roots=False,
        )
        if extra_roots:
            roots = roots + list(extra_roots)

        if roots:
            try:
                return authorize_vfs_path(
                    raw_url,
                    roots,
                    allow_hidden=False,
                    allowed_suffixes=allowed_suffixes,
                    require_local=require_local,
                )
            except PathTraversalError:
                if not allow_module_sidecars:
                    raise
        elif not allow_module_sidecars:
            raise PathTraversalError("No authorized media roots for current user")

        # Second chance: sidecar files under project_config/modules/
        sidecar_suffixes = allowed_suffixes or cls.ALLOWED_MODULE_SIDECAR_SUFFIXES
        shared_mod_root = cls.get_module_storage_root(app)
        if effective_user is None or not getattr(effective_user, 'is_authenticated', False):
            raise PathTraversalError("Authentication required")

        if getattr(effective_user, 'is_admin', False):
            mod_roots = [shared_mod_root]
        else:
            # Non-admin users may only access shared module sidecars inside
            # module subfolders explicitly granted to them by Admin.
            all_user_roots = cls.get_allowed_roots(
                app,
                user=effective_user,
                module_scope=module_scope,
                local_only=True,
                include_module_roots=True,
            )
            mod_roots = [r for r in all_user_roots if r.startswith(shared_mod_root)]
            if not mod_roots:
                raise PathTraversalError("Access denied: no authorized folders for this path")

        return authorize_vfs_path(
            raw_url,
            mod_roots,
            allow_hidden=False,
            allowed_suffixes=sidecar_suffixes,
            require_local=True,
        )

    @classmethod
    def init_app(cls, app, socketio=None):
        # Harden Flask's session cookie defaults (Flask initializes
        # SESSION_COOKIE_SAMESITE to None, so setdefault() would leave it unset).
        app.config['SESSION_COOKIE_HTTPONLY'] = True
        if not app.config.get('SESSION_COOKIE_SAMESITE'):
            app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
        if os.environ.get('ANAGNORISIS_HTTPS', '').strip().lower() in ('1', 'true', 'yes'):
            app.config['SESSION_COOKIE_SECURE'] = True
        app.config.setdefault('WTF_CSRF_TIME_LIMIT', 3600 * 12)

        # Optional ProxyFix for TLS-terminating reverse proxies (e.g. Caddy /
        # Nginx with TLS 1.3 + ML-KEM post-quantum key exchange).
        proxy_hops = int(os.environ.get('ANAGNORISIS_PROXY_HOPS', '0') or '0')
        if proxy_hops > 0:
            app.wsgi_app = ProxyFix(
                app.wsgi_app,
                x_for=proxy_hops,
                x_proto=proxy_hops,
                x_host=proxy_hops,
            )

        # Env-var HTTP Basic auth has been retired in favor of multi-user accounts.
        if os.environ.get('ANAGNORISIS_USERNAME') or os.environ.get('ANAGNORISIS_PASSWORD'):
            print(
                "[Security] Notice: ANAGNORISIS_USERNAME / ANAGNORISIS_PASSWORD env-var auth "
                "has been removed. Authentication is now managed via user accounts (/setup and /login)."
            )

        # ---- ESTABLISHED AUTH / CSRF / RATE-LIMIT EXTENSIONS ----
        login_manager = LoginManager()
        login_manager.init_app(app)
        login_manager.login_view = 'auth_login'
        login_manager.session_protection = 'basic'

        def resolve_request_user():
            """Resolve the active User from Bearer token, read-only media api_key,
            or the server-side DB session token stored in the Flask cookie.
            """
            # 1. Stateless Authorization: Bearer <token> (TV, mobile, API clients)
            auth_hdr = request.headers.get('Authorization', '')
            if auth_hdr.startswith('Bearer '):
                bearer = auth_hdr[7:].strip()
                user = resolve_session(bearer)
                if user is not None:
                    g._anag_auth_method = 'bearer'
                    g._anag_raw_token = bearer
                    set_request_user(user)
                    return user
                return None

            # 2. Query-string ?api_key=<token> ONLY on read-only media/stream GET/HEAD
            #    endpoints (required by <video>, <audio>, <img>, and Tizen AVPlay).
            if request.method in ('GET', 'HEAD') and request.path.startswith(_MEDIA_API_KEY_PREFIXES):
                api_key = request.args.get('api_key', '').strip()
                if api_key:
                    user = resolve_session(api_key)
                    if user is not None:
                        g._anag_auth_method = 'api_key'
                        g._anag_raw_token = api_key
                        set_request_user(user)
                        return user
                    return None

            # 3. Standard browser session cookie (desktop web UI & browser /tv)
            raw_token = session.get(SESSION_TOKEN_KEY)
            user = resolve_session(raw_token)
            if user is not None:
                g._anag_auth_method = 'cookie'
                g._anag_raw_token = raw_token
                set_request_user(user)
            return user

        @login_manager.user_loader
        def _load_user(user_id):
            # Always bind Flask-Login's user loading to an active server-side session
            # so disabling a user or revoking sessions takes effect immediately.
            user = resolve_request_user()
            if user is not None and str(user.id) == str(user_id):
                return user
            return None

        @login_manager.request_loader
        def _load_user_from_request(_req):
            return resolve_request_user()

        csrf = CSRFProtect()
        csrf.init_app(app)

        limiter = Limiter(
            key_func=get_remote_address,
            storage_uri='memory://',
            default_limits=[],
            enabled=not bool(app.config.get('TESTING', False)),
        )
        limiter.init_app(app)

        def is_request_authenticated(*, allow_session_cookie: bool = True) -> bool:
            return resolve_request_user() is not None

        def unauthorized_response() -> Response:
            return Response(
                "Unauthorized access. Please sign in.",
                status=401,
            )

        def auth_decorator(f):
            @wraps(f)
            def decorated(*args, **kwargs):
                if resolve_request_user() is None:
                    if _wants_html_redirect():
                        if not has_any_users():
                            return redirect(url_for('auth_setup'))
                        return redirect(url_for('auth_login', next=request.full_path.rstrip('?')))
                    return unauthorized_response()
                return f(*args, **kwargs)
            return decorated

        def admin_required(f):
            @wraps(f)
            def decorated(*args, **kwargs):
                user = resolve_request_user()
                if user is None:
                    if _wants_html_redirect():
                        if not has_any_users():
                            return redirect(url_for('auth_setup'))
                        return redirect(url_for('auth_login', next=request.full_path.rstrip('?')))
                    return unauthorized_response()
                if not getattr(user, 'is_admin', False):
                    abort(403)
                return f(*args, **kwargs)
            return decorated

        # Expose helpers on app for routes, modules, and diagnostics
        app.login_manager = login_manager
        app.csrf = csrf
        app.limiter = limiter
        app.auth_decorator = auth_decorator
        app.admin_required = admin_required
        app.auth_active = True
        app.is_request_authenticated = is_request_authenticated
        app.resolve_request_user = resolve_request_user
        app.socketio_handlers = {}

        # ---- HTTP SECURITY HEADERS (+ SCOPED BEARER-ONLY CORS FOR /api/v1 & MEDIA) ----
        @app.after_request
        def add_security_headers(response):
            response.headers.setdefault('X-Content-Type-Options', 'nosniff')
            response.headers.setdefault('X-Frame-Options', 'DENY')
            response.headers.setdefault('Referrer-Policy', 'same-origin')

            # Cross-origin TV (.wgt file://) and mobile clients talk to /api/v1/*
            # and read-only media routes using Bearer tokens / api_key (never
            # cookies, so Access-Control-Allow-Credentials is intentionally omitted).
            if request.path.startswith(_CORS_API_PREFIXES):
                response.headers['Access-Control-Allow-Origin'] = '*'
                response.headers['Access-Control-Allow-Headers'] = (
                    'Authorization, Content-Type, X-CSRFToken, Range'
                )
                response.headers['Access-Control-Allow-Methods'] = (
                    'GET, POST, DELETE, OPTIONS, HEAD'
                )
                response.headers['Access-Control-Expose-Headers'] = (
                    'Content-Range, Accept-Ranges, Content-Length'
                )
            return response

        # ---- HTTP BEFORE-REQUEST PATH TRAVERSAL GUARD ----
        # Runs BEFORE auth so traversal probes are rejected with 403 immediately.
        @app.before_request
        def block_path_traversal():
            check_values = [request.path]
            check_values.extend(request.args.values())
            # Do not inspect password fields for traversal patterns (users may
            # legitimately choose passwords containing '..' or slashes).
            for k, v in request.form.items():
                if k in ('password', 'current_password', 'new_password', 'confirm_password'):
                    continue
                check_values.append(v)

            if request.is_json:
                json_body = request.get_json(silent=True)
                if json_body is not None:
                    check_values.extend(iter_payload_strings(
                        json_body,
                        skip_keys={'password', 'current_password', 'new_password', 'confirm_password'},
                    ))

            bad = find_dangerous_value(check_values)
            if bad is not None:
                print(f"[Security] Path traversal attempt blocked: {bad}")
                abort(403)

        # ---- HTTP BEFORE-REQUEST MULTI-USER AUTH GATE ----
        @app.before_request
        def before_request_auth():
            path = request.path

            # CORS preflight requests for /api/v1/* and media endpoints carry no auth.
            if request.method == 'OPTIONS' and path.startswith(_CORS_API_PREFIXES):
                return Response('', status=204)

            # Static assets (CSS/JS/logo/themes) are required to render /login and /setup.
            if path.startswith('/static/'):
                return None

            # Public health/discovery ping for TV & mobile setup screens (no private data).
            if path == '/api/v1/ping':
                return None

            # Shared TV frontend shell (/tv) — static HTML/JS/CSS only; all library
            # data still requires authentication via /api/v1/*.
            if path == '/tv' or path.startswith('/tv/'):
                return None

            # Loopback-only operational status endpoint used by local health
            # checks and scripts/auto_update.sh (never reachable from LAN or
            # through a reverse proxy).
            if path == '/internal/status':
                peer = request.environ.get('REMOTE_ADDR', '')
                has_proxy_hdr = any(
                    h in request.headers for h in ('X-Forwarded-For', 'X-Real-IP', 'Forwarded')
                )
                if peer in ('127.0.0.1', '::1') and not has_proxy_hdr:
                    return None
                abort(403)

            # Before the first Admin account exists, lock everything to /setup.
            if not has_any_users():
                if path == '/setup':
                    return None
                if _wants_html_redirect():
                    return redirect('/setup')
                return unauthorized_response()

            # Once at least one user exists, /setup is permanently locked.
            if path == '/setup':
                return redirect('/login')

            # Unauthenticated visitors may reach /login, single-use /invite/<token>
            # links, and public /api/v1/ auth & device-pairing endpoints.
            if path == '/login' or path.startswith('/invite/') or path in _PUBLIC_API_V1_PATHS:
                return None

            user = resolve_request_user()
            if user is None:
                session.pop(SESSION_TOKEN_KEY, None)
                if _wants_html_redirect():
                    next_url = request.full_path.rstrip('?')
                    if is_safe_redirect_target(next_url):
                        return redirect(url_for('auth_login', next=next_url))
                    return redirect(url_for('auth_login'))
                return unauthorized_response()

            return None

        # ---- SOCKET.IO GUARDS (WSGI + CONNECT + EVERY EVENT) ----
        if socketio is not None:
            cls._install_socketio_guards(
                app=app,
                socketio=socketio,
                resolve_user_fn=resolve_request_user,
                unauthorized_response_fn=unauthorized_response,
            )

    @classmethod
    def _install_socketio_guards(
        cls,
        *,
        app,
        socketio,
        resolve_user_fn,
        unauthorized_response_fn,
    ):
        """Protect Socket.IO at all three layers:
        1. Outer WSGI middleware on /socket.io (before Engine.IO sees the request)
        2. Every 'connect' handler (rejects unauthenticated clients + joins user/admin rooms)
        3. Every Socket.IO event handler (re-validates session + path-traversal validation)
        """
        # 1. Wrap app.wsgi_app outside _SocketIOMiddleware
        sockio_mw = getattr(socketio, 'sockio_mw', None)
        socketio_path = getattr(sockio_mw, 'engineio_path', '/socket.io/')
        app.wsgi_app = _SocketIOSecurityMiddleware(
            app.wsgi_app,
            app,
            socketio_path,
            resolve_user_fn=resolve_user_fn,
            unauthorized_response_fn=unauthorized_response_fn,
        )

        # 2. Wrap socketio.on() so every handler registered via @socketio.on()
        #    OR socketio.on_event() is automatically guarded.
        original_on = socketio.on

        def guarded_on(message, namespace=None):
            base_decorator = original_on(message, namespace=namespace)

            def decorator(handler):
                if message == 'connect':
                    param_count = len(inspect.signature(handler).parameters)

                    @wraps(handler)
                    def guarded_connect(auth=None):
                        user = resolve_user_fn()
                        if user is None:
                            print("[Security] Rejected unauthenticated Socket.IO connect")
                            raise ConnectionRefusedError("Unauthorized")
                        # Join per-user room (for personal training progress) and
                        # admins room (for global Task Manager & log streaming).
                        try:
                            join_room(f"user:{user.id}")
                            if getattr(user, 'is_admin', False):
                                join_room("admins")
                        except Exception:
                            pass
                        if param_count == 0:
                            return handler()
                        return handler(auth)

                    return base_decorator(guarded_connect)

                if message == 'disconnect':
                    return base_decorator(handler)

                # Expose the underlying handler on app so /api/v1/ can call
                # external modules (e.g. YouTube, WebSearch) dynamically inside
                # an authenticated HTTP request without duplicating module logic.
                app.socketio_handlers[message] = handler

                @wraps(handler)
                def guarded_event(*args, **kwargs):
                    user = resolve_user_fn()
                    if user is None:
                        print(f"[Security] Blocked unauthenticated Socket.IO event: {message}")
                        return {'error': 'Unauthorized'}

                    if message not in NON_PATH_SOCKET_EVENTS:
                        payload_strings = list(
                            iter_payload_strings(args, skip_keys=NON_PATH_PAYLOAD_KEYS)
                        )
                        if kwargs:
                            payload_strings.extend(
                                iter_payload_strings(kwargs, skip_keys=NON_PATH_PAYLOAD_KEYS)
                            )
                        bad = find_dangerous_value(payload_strings)
                        if bad is not None:
                            print(
                                f"[Security] Blocked Socket.IO path traversal in "
                                f"event '{message}': {bad}"
                            )
                            return {'error': 'Forbidden: invalid path'}

                    return handler(*args, **kwargs)

                return base_decorator(guarded_event)

            return decorator

        socketio.on = guarded_on

        # 3. Register a default guarded 'connect' handler immediately so even if
        #    no module registers one, unauthenticated connections are still refused
        #    and authenticated sockets join their user/admin rooms.
        @socketio.on('connect')
        def _default_connect():
            pass
