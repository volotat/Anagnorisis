import hashlib
import hmac
import inspect
import os
import secrets
from functools import wraps
from urllib.parse import unquote

from flask import Response, abort, request, session
from flask_socketio import ConnectionRefusedError

from anagnorisis_core.storage.file_paths import (
    AuthorizedPath,
    PathTraversalError,
    authorize_vfs_path,
)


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
                 auth_active, is_authenticated_fn, unauthorized_response_fn):
        self._wsgi_app = wsgi_app
        self._flask_app = flask_app
        cleaned = '/' + socketio_path.strip('/')
        self._bare_path = cleaned
        self._prefix_path = cleaned + '/'
        self._auth_active = auth_active
        self._is_authenticated = is_authenticated_fn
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

                    # 2. Authentication check (Basic Auth header OR signed session cookie)
                    if self._auth_active and not self._is_authenticated(allow_session_cookie=True):
                        print(f"[Security] Blocked unauthenticated Socket.IO {method} request: {path}")
                        resp = self._unauthorized_response()
                        return resp(environ, start_response)

        return self._wsgi_app(environ, start_response)


# ---------------------------------------------------------------------------
# SecurityManager
# ---------------------------------------------------------------------------

class SecurityManager:
    """Manages Authentication, CORS origin policy, and Path-Traversal Guards
    across both standard Flask HTTP routes and Flask-SocketIO traffic.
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
    def get_allowed_roots(cls, app, *, local_only: bool = False) -> list[str]:
        """Return all media roots the current request is permitted to access.

        In single-user mode this collects ``osfs:///mnt/media/`` plus any
        configured servers in ``app.user_cfg.servers`` (and any local module
        ``media_directory`` configured under ``app.cfg``). When multi-user
        accounts are added, this single hook becomes the place to scope roots
        to ``current_user``.
        """
        roots: list[str] = ['osfs:///mnt/media/']

        user_cfg = getattr(app, 'user_cfg', None)
        if user_cfg is not None and hasattr(user_cfg, 'servers'):
            for srv in (user_cfg.servers or ()):
                srv_url = srv.get('url') if hasattr(srv, 'get') else getattr(srv, 'url', None)
                if srv_url:
                    roots.append(str(srv_url).rstrip('/') + '/')

        # Deduplicate while preserving order
        seen = set()
        unique: list[str] = []
        for r in roots:
            if local_only and not r.startswith('osfs://'):
                continue
            if r not in seen:
                seen.add(r)
                unique.append(r)
        return unique

    @classmethod
    def get_module_storage_root(cls, app) -> str:
        """Canonical VFS root for module sidecar storage (``project_config/modules/``)."""
        cfg = getattr(app, 'cfg', None)
        base = None
        if cfg is not None and hasattr(cfg, 'main'):
            base = cfg.main.get('project_config_directory') if hasattr(cfg.main, 'get') else getattr(cfg.main, 'project_config_directory', None)
        if not base:
            base = '/mnt/project_config'
        modules_dir = os.path.join(str(base), 'modules').rstrip('/') + '/'
        return f'osfs://{modules_dir}'

    @classmethod
    def authorize_path(
        cls,
        app,
        raw_url: str,
        *,
        require_local: bool = False,
        allow_module_sidecars: bool = False,
        allowed_suffixes: tuple[str, ...] | None = None,
        extra_roots: list[str] | None = None,
    ) -> AuthorizedPath:
        """Authorize *raw_url* against the application's allowed media roots.

        When *allow_module_sidecars* is True, paths under
        ``<project_config>/modules/`` are also permitted, strictly restricted to
        sidecar extensions (``.link``, ``.preview.jpg``, ``.preview.png``,
        ``.meta``) so files like ``cookies.txt`` or ``project.db`` are never exposed.
        """
        roots = cls.get_allowed_roots(app, local_only=require_local)
        if extra_roots:
            roots = roots + list(extra_roots)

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

        # Second chance: sidecar files under project_config/modules/
        sidecar_suffixes = allowed_suffixes or cls.ALLOWED_MODULE_SIDECAR_SUFFIXES
        return authorize_vfs_path(
            raw_url,
            [cls.get_module_storage_root(app)],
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

        # Read credentials from environment
        auth_username = os.environ.get('ANAGNORISIS_USERNAME')
        auth_password = os.environ.get('ANAGNORISIS_PASSWORD')

        # Authentication is active only if BOTH username and password are set and non-empty.
        auth_active = bool(auth_username and auth_password)

        if auth_active:
            print("HTTP Basic + Socket.IO Authentication is ACTIVE.")
        else:
            print(
                "HTTP Basic + Socket.IO Authentication is INACTIVE "
                "(ANAGNORISIS_USERNAME or ANAGNORISIS_PASSWORD not set or empty)."
            )

        # Derive a per-process HMAC token tied to both SECRET_KEY and the active
        # credentials so signed session cookies never contain the password and are
        # automatically invalidated whenever credentials or SECRET_KEY change.
        secret_key = str(app.config.get('SECRET_KEY') or '')
        if auth_active:
            expected_session_token = hmac.new(
                secret_key.encode('utf-8'),
                f"{auth_username}\0{auth_password}".encode('utf-8'),
                hashlib.sha256,
            ).hexdigest()
        else:
            expected_session_token = ''

        def verify_credentials(username: str | None, password: str | None) -> bool:
            if not auth_active or username is None or password is None:
                return False
            user_ok = hmac.compare_digest(username, auth_username)
            pass_ok = hmac.compare_digest(password, auth_password)
            return user_ok and pass_ok

        def is_request_authenticated(*, allow_session_cookie: bool = False) -> bool:
            """Check whether the current Flask request carries valid credentials.

            If an Authorization header is present, it is ALWAYS authoritative
            (invalid explicit credentials never fall back to a session cookie).
            When no Authorization header is sent (e.g. a browser WebSocket upgrade
            that omits Basic Auth headers), *allow_session_cookie=True* accepts
            the signed HttpOnly session cookie stamped during HTTP login.
            """
            if not auth_active:
                return True

            has_auth_header = 'Authorization' in request.headers
            auth = request.authorization
            if has_auth_header or auth is not None:
                if auth is None or (auth.type or '').lower() != 'basic':
                    return False
                return verify_credentials(auth.username, auth.password)

            if allow_session_cookie:
                sess_user = session.get('_anag_auth_user')
                sess_token = session.get('_anag_auth_token')
                if isinstance(sess_user, str) and isinstance(sess_token, str):
                    return (
                        hmac.compare_digest(sess_user, auth_username)
                        and hmac.compare_digest(sess_token, expected_session_token)
                    )

            return False

        def stamp_authenticated_session() -> None:
            """Stamp a signed session cookie after HTTP Basic Auth succeeds so
            follow-up Socket.IO WebSocket upgrades remain authenticated across
            all browsers."""
            if not auth_active:
                return
            if (
                session.get('_anag_auth_user') != auth_username
                or session.get('_anag_auth_token') != expected_session_token
            ):
                session['_anag_auth_user'] = auth_username
                session['_anag_auth_token'] = expected_session_token

        def unauthorized_response() -> Response:
            return Response(
                "Unauthorized access. Please provide valid credentials.",
                status=401,
                headers={'WWW-Authenticate': 'Basic realm="Anagnorisis"'},
            )

        def auth_decorator(f):
            if not auth_active:
                return f

            @wraps(f)
            def decorated(*args, **kwargs):
                if not is_request_authenticated(allow_session_cookie=False):
                    return unauthorized_response()
                stamp_authenticated_session()
                return f(*args, **kwargs)

            return decorated

        # Expose helpers on app for routes and diagnostics
        app.auth_decorator = auth_decorator
        app.auth_active = auth_active
        app.is_request_authenticated = is_request_authenticated

        # ---- HTTP SECURITY HEADERS ----
        @app.after_request
        def add_security_headers(response):
            response.headers.setdefault('X-Content-Type-Options', 'nosniff')
            response.headers.setdefault('X-Frame-Options', 'DENY')
            response.headers.setdefault('Referrer-Policy', 'same-origin')
            return response

        # ---- HTTP BEFORE-REQUEST AUTH ----
        @app.before_request
        def before_request_auth():
            if not auth_active:
                return None
            if not is_request_authenticated(allow_session_cookie=False):
                return unauthorized_response()
            stamp_authenticated_session()
            return None

        # ---- HTTP BEFORE-REQUEST PATH TRAVERSAL GUARD ----
        @app.before_request
        def block_path_traversal():
            check_values = [request.path]
            check_values.extend(request.args.values())
            check_values.extend(request.form.values())

            if request.is_json:
                json_body = request.get_json(silent=True)
                if json_body is not None:
                    check_values.extend(iter_payload_strings(json_body))

            bad = find_dangerous_value(check_values)
            if bad is not None:
                print(f"[Security] Path traversal attempt blocked: {bad}")
                abort(403)

        # ---- SOCKET.IO GUARDS (WSGI + CONNECT + EVERY EVENT) ----
        if socketio is not None:
            cls._install_socketio_guards(
                app=app,
                socketio=socketio,
                auth_active=auth_active,
                is_authenticated_fn=is_request_authenticated,
                unauthorized_response_fn=unauthorized_response,
            )

    @classmethod
    def _install_socketio_guards(
        cls,
        *,
        app,
        socketio,
        auth_active: bool,
        is_authenticated_fn,
        unauthorized_response_fn,
    ):
        """Protect Socket.IO at all three layers:
        1. Outer WSGI middleware on /socket.io (before Engine.IO sees the request)
        2. Every 'connect' handler (rejects unauthenticated clients before logs/state emit)
        3. Every Socket.IO event handler (enforces auth + path-traversal validation)
        """
        # 1. Wrap app.wsgi_app outside _SocketIOMiddleware
        sockio_mw = getattr(socketio, 'sockio_mw', None)
        socketio_path = getattr(sockio_mw, 'engineio_path', '/socket.io/')
        app.wsgi_app = _SocketIOSecurityMiddleware(
            app.wsgi_app,
            app,
            socketio_path,
            auth_active=auth_active,
            is_authenticated_fn=is_authenticated_fn,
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
                        if auth_active and not is_authenticated_fn(allow_session_cookie=True):
                            print("[Security] Rejected unauthenticated Socket.IO connect")
                            raise ConnectionRefusedError("Unauthorized")
                        if param_count == 0:
                            return handler()
                        return handler(auth)

                    return base_decorator(guarded_connect)

                if message == 'disconnect':
                    return base_decorator(handler)

                @wraps(handler)
                def guarded_event(*args, **kwargs):
                    if auth_active and not is_authenticated_fn(allow_session_cookie=True):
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
        #    no module registers one, unauthenticated connections are still refused.
        @socketio.on('connect')
        def _default_connect():
            pass
