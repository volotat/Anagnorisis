"""src/api_v1 — Versioned JSON REST API for TV, mobile, and external front-ends.

All alternative front-ends (Samsung Tizen TV, browser /tv mode, future iOS and
Android apps) talk exclusively to ``/api/v1/*`` using stateless Bearer tokens
backed by the shared ``user_sessions`` table (or the existing session cookie
when opened in the same browser at ``/tv``).

The existing desktop web UI (Jinja + Socket.IO) continues to run untouched.
"""
from __future__ import annotations

import os
from flask import Blueprint, abort, current_app, g, jsonify, redirect, request, send_from_directory
from flask_wtf.csrf import CSRFError, validate_csrf

api_v1_bp = Blueprint('api_v1', __name__, url_prefix='/api/v1')

# Public auth/discovery endpoints that do not require an existing session or CSRF.
_CSRF_EXEMPT_PUBLIC_ENDPOINTS = frozenset({
    'api_v1.ping',
    'api_v1.auth_login',
    'api_v1.auth_device_start',
    'api_v1.auth_device_poll',
})


@api_v1_bp.before_request
def _enforce_api_csrf_for_cookie_sessions():
    """Keep cookie-authenticated API writes CSRF-protected while letting
    stateless Bearer-token clients (Tizen TV, iOS, Android) work without cookies.
    """
    if request.method in ('GET', 'HEAD', 'OPTIONS'):
        return None
    if request.endpoint in _CSRF_EXEMPT_PUBLIC_ENDPOINTS:
        return None

    # Bearer-token requests carry an explicit Authorization header, which
    # browsers never attach automatically cross-site (inherently CSRF-safe).
    if getattr(g, '_anag_auth_method', None) == 'bearer':
        return None

    # Cookie-authenticated browser clients (e.g. /tv opened in a desktop browser)
    # must pass the X-CSRFToken header returned by GET /api/v1/auth/me.
    token = request.headers.get('X-CSRFToken') or request.headers.get('X-CSRF-Token')
    if not token:
        return jsonify({'ok': False, 'error': 'Missing CSRF token'}), 400
    try:
        validate_csrf(token)
    except CSRFError as exc:
        return jsonify({'ok': False, 'error': f'Invalid CSRF token: {exc}'}), 400
    return None


def register_api_v1(app) -> None:
    """Register the ``/api/v1`` blueprint and browser ``/tv`` static routes on *app*."""
    # Import route modules so their decorators bind to api_v1_bp before registration.
    from . import auth, library, media  # noqa: F401

    # Apply rate limits to public auth & device-pairing endpoints cleanly.
    limiter = getattr(app, 'limiter', None)
    if limiter is not None:
        limiter.limit("10 per minute; 60 per hour")(auth.auth_login)
        limiter.limit("15 per minute; 120 per hour")(auth.auth_device_start)
        limiter.limit("60 per minute")(auth.auth_device_poll)

    # Exempt blueprint from Flask-WTF's global form-CSRF check because
    # _enforce_api_csrf_for_cookie_sessions handles Bearer vs cookie CSRF above.
    csrf = getattr(app, 'csrf', None)
    if csrf is not None:
        csrf.exempt(api_v1_bp)

    app.register_blueprint(api_v1_bp)
    _register_tv_web_routes(app)


def _register_tv_web_routes(app) -> None:
    """Serve ``clients/tv-web/`` at ``/tv/`` so TV Mode works in any browser too.

    ``/tv`` redirects to ``/tv/`` so relative asset paths (``css/tv.css``,
    ``js/app.js``, ``vendor/*``) resolve cleanly under ``/tv/`` while remaining
    100% compatible with Samsung Tizen's packaged ``file://`` origin.
    """
    tv_web_dir = os.path.join(app.root_folder, 'clients', 'tv-web')

    @app.route('/tv', endpoint='tv_web_index')
    def redirect_tv_index():
        return redirect('/tv/', code=302)

    @app.route('/tv/', endpoint='tv_web_index_slash')
    def serve_tv_index():
        if not os.path.isdir(tv_web_dir):
            abort(404)
        return send_from_directory(tv_web_dir, 'index.html')

    @app.route('/tv/<path:filename>', endpoint='tv_web_static')
    def serve_tv_static(filename):
        if not os.path.isdir(tv_web_dir):
            abort(404)
        parts = [p for p in filename.replace('\\', '/').split('/') if p]
        if any(p.startswith('.') for p in parts):
            abort(403)
        return send_from_directory(tv_web_dir, filename)
