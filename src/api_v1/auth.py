"""src/api_v1/auth.py — Ping, Bearer-token login/logout, profile, and TV device pairing."""
from __future__ import annotations

from flask import current_app, g, jsonify, request, session
from flask_login import logout_user
from flask_wtf.csrf import generate_csrf

from src.app_factory.security_manager import SESSION_TOKEN_KEY
from src.user_context import get_allowed_module_names, get_current_user
from src.user_manager import (
    DEFAULT_DEVICE_PAIRING_TTL_MINUTES,
    DEFAULT_DEVICE_SESSION_TTL_DAYS,
    UserError,
    approve_device_pairing,
    authenticate_user,
    create_session,
    format_user_code,
    has_any_users,
    poll_device_pairing,
    revoke_session,
    start_device_pairing,
)
from . import api_v1_bp


def _get_limiter():
    return getattr(current_app, 'limiter', None)


def _user_payload(user) -> dict:
    extension_names = list(getattr(current_app, 'extension_names', []) or [])
    allowed = get_allowed_module_names(current_app, user, extension_names)
    data = user.as_public_dict()
    data['can_rate_files'] = bool(getattr(user, 'can_rate_files', False))
    data['can_write_files'] = bool(getattr(user, 'can_write_files', False))
    data['allowed_modules'] = allowed
    return data


@api_v1_bp.route('/ping', methods=['GET'], endpoint='ping')
def ping():
    """Public discovery endpoint so TV and mobile apps can test server URLs
    (such as a LAN hostname or IP) before prompting for login/pairing.
    """
    return jsonify({
        'ok': True,
        'app': 'Anagnorisis',
        'api_version': '1',
        'has_users': has_any_users(),
        'ready': bool(getattr(current_app, 'extensions_initialized', False)),
    })


@api_v1_bp.route('/auth/login', methods=['POST'], endpoint='auth_login')
def auth_login():
    """Exchange username + password for a revocable 90-day Bearer token."""
    payload = request.get_json(silent=True) or {}
    username = (payload.get('username') or '').strip()
    password = payload.get('password') or ''
    device_name = (payload.get('device_name') or request.headers.get('User-Agent') or 'API Client').strip()[:128]

    if not username or not password:
        return jsonify({'ok': False, 'error': 'Username and password are required.'}), 400

    user = authenticate_user(username, password)
    if user is None:
        return jsonify({'ok': False, 'error': 'Invalid username or password.'}), 401

    token = create_session(
        user,
        user_agent=f"Client: {device_name}",
        ttl_days=DEFAULT_DEVICE_SESSION_TTL_DAYS,
    )
    return jsonify({
        'ok': True,
        'token': token,
        'token_type': 'Bearer',
        'user': _user_payload(user),
    })


@api_v1_bp.route('/auth/logout', methods=['POST'], endpoint='auth_logout')
def auth_logout():
    """Revoke the active Bearer token (or browser cookie session)."""
    auth_method = getattr(g, '_anag_auth_method', None)
    raw_token = getattr(g, '_anag_raw_token', None)

    if auth_method == 'bearer' and raw_token:
        revoke_session(raw_token)
        return jsonify({'ok': True})

    cookie_token = session.pop(SESSION_TOKEN_KEY, None)
    revoke_session(cookie_token or raw_token)
    logout_user()
    session.clear()
    return jsonify({'ok': True})


@api_v1_bp.route('/auth/me', methods=['GET'], endpoint='auth_me')
def auth_me():
    """Return the signed-in user's profile, capabilities, and CSRF token (for browser /tv)."""
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401

    return jsonify({
        'ok': True,
        'auth_method': getattr(g, '_anag_auth_method', 'cookie'),
        'csrf_token': generate_csrf(),
        'ready': bool(getattr(current_app, 'extensions_initialized', False)),
        'user': _user_payload(user),
    })


@api_v1_bp.route('/auth/device/start', methods=['POST'], endpoint='auth_device_start')
def auth_device_start():
    """Start a YouTube-TV-style 6-character device pairing flow.

    The TV keeps ``device_code`` privately for polling and displays ``user_code``
    (e.g. ``K4M-9XP``) along with instructions to approve it at ``/account``.
    """
    payload = request.get_json(silent=True) or {}
    device_name = (payload.get('device_name') or 'Smart TV').strip()[:128]
    try:
        row, raw_device_code = start_device_pairing(device_name)
    except UserError as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 503

    return jsonify({
        'ok': True,
        'device_code': raw_device_code,
        'user_code': format_user_code(row.user_code),
        'expires_in': DEFAULT_DEVICE_PAIRING_TTL_MINUTES * 60,
        'poll_interval': 3,
        'verify_path': '/account#pair-device',
    })


@api_v1_bp.route('/auth/device/poll', methods=['POST'], endpoint='auth_device_poll')
def auth_device_poll():
    """Poll whether a pending device pairing code has been approved by a user."""
    payload = request.get_json(silent=True) or {}
    device_code = payload.get('device_code') or ''
    status, token, user = poll_device_pairing(device_code)

    if status == 'pending':
        return jsonify({'ok': True, 'status': 'pending'})
    if status == 'approved' and token and user is not None:
        return jsonify({
            'ok': True,
            'status': 'approved',
            'token': token,
            'token_type': 'Bearer',
            'user': _user_payload(user),
        })
    return jsonify({'ok': False, 'status': 'expired', 'error': 'Pairing code expired or invalid.'}), 410


@api_v1_bp.route('/auth/device/approve', methods=['POST'], endpoint='auth_device_approve')
def auth_device_approve():
    """Approve a pending TV/device pairing code as the currently signed-in user."""
    user = get_current_user()
    if user is None:
        return jsonify({'ok': False, 'error': 'Unauthorized'}), 401

    payload = request.get_json(silent=True) or {}
    user_code = payload.get('user_code') or ''
    try:
        row = approve_device_pairing(user, user_code)
    except UserError as exc:
        return jsonify({'ok': False, 'error': str(exc)}), 400

    return jsonify({
        'ok': True,
        'device_name': row.device_name,
        'approved_by': user.username,
    })
