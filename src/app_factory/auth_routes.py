"""auth_routes.py — First-run /setup, /login, /invite/<token>, /logout, and /account routes."""
from __future__ import annotations

import os
from datetime import datetime
from flask import make_response, redirect, render_template, request, session, url_for
from flask_login import login_user, logout_user

from src.app_factory.security_manager import (
    SESSION_TOKEN_KEY,
    is_safe_redirect_target,
)
from src.db_models import FilesLibrary, db
from src.user_context import get_current_user, get_project_config_dir, get_user_paths
from src.user_manager import (
    SetupAlreadyCompletedError,
    UserError,
    accept_invite,
    approve_device_pairing,
    authenticate_user,
    change_password,
    create_initial_admin,
    create_session,
    get_valid_invite,
    has_any_users,
    hash_session_token,
    list_user_sessions,
    resolve_session,
    revoke_session,
    revoke_session_by_id,
    verify_password,
)


def _detect_legacy_data(app) -> bool:
    """True if this instance already holds pre-multi-user memories, models, or ratings."""
    base = get_project_config_dir(app)
    for folder in ('memory', 'models'):
        path = os.path.join(base, folder)
        if os.path.isdir(path):
            try:
                if any(os.scandir(path)):
                    return True
            except OSError:
                pass
    try:
        if db.session.query(FilesLibrary.id).first() is not None:
            return True
    except Exception:
        pass
    return False


def register_auth_routes(app) -> None:
    """Register /setup, /login, /logout, and /account routes on *app*."""
    limiter = getattr(app, 'limiter', None)

    def _limit(rule_str: str):
        if limiter is not None:
            return limiter.limit(rule_str)
        return lambda f: f

    @app.route('/setup', methods=['GET', 'POST'], endpoint='auth_setup')
    @_limit("10 per minute; 30 per hour")
    def setup_initial_admin():
        if has_any_users():
            return redirect(url_for('auth_login'))

        error = None
        has_legacy = _detect_legacy_data(app)

        if request.method == 'POST':
            username = request.form.get('username', '')
            display_name = request.form.get('display_name', '')
            password = request.form.get('password', '')
            confirm_password = request.form.get('confirm_password', '')

            if password != confirm_password:
                error = "Passwords do not match."
            else:
                try:
                    admin = create_initial_admin(
                        username=username,
                        password=password,
                        display_name=display_name,
                        app=app,
                    )
                    raw_token = create_session(
                        admin,
                        user_agent=request.headers.get('User-Agent'),
                    )
                    session[SESSION_TOKEN_KEY] = raw_token
                    login_user(admin, remember=False)
                    return redirect('/')
                except SetupAlreadyCompletedError:
                    return redirect(url_for('auth_login'))
                except UserError as exc:
                    error = str(exc)

        return render_template(
            '_auth/setup.html',
            error=error,
            has_legacy=has_legacy,
            username_value=request.form.get('username', ''),
            display_name_value=request.form.get('display_name', ''),
        )

    @app.route('/login', methods=['GET', 'POST'], endpoint='auth_login')
    @_limit("10 per minute; 60 per hour")
    def login():
        if not has_any_users():
            return redirect(url_for('auth_setup'))

        if get_current_user() is not None:
            return redirect('/')

        error = None
        next_url = request.args.get('next') or request.form.get('next') or '/'
        if not is_safe_redirect_target(next_url):
            next_url = '/'

        if request.method == 'POST':
            username = request.form.get('username', '')
            password = request.form.get('password', '')
            user = authenticate_user(username, password)
            if user is None:
                error = "Invalid username or password."
            else:
                raw_token = create_session(
                    user,
                    user_agent=request.headers.get('User-Agent'),
                )
                session[SESSION_TOKEN_KEY] = raw_token
                login_user(user, remember=False)
                return redirect(next_url)

        return render_template(
            '_auth/login.html',
            error=error,
            next_url=next_url,
            username_value=request.form.get('username', ''),
        )

    @app.route('/invite/<token>', methods=['GET', 'POST'], endpoint='auth_invite')
    @_limit("10 per minute; 30 per hour")
    def accept_invite_route(token):
        if not has_any_users():
            return redirect(url_for('auth_setup'))

        def _no_leak_response(html: str, status: int = 200):
            # Prevent browsers/proxies from caching or leaking the temporary
            # invite key in the URL via Referer headers.
            resp = make_response(html, status)
            resp.headers['Cache-Control'] = 'no-store'
            resp.headers['Referrer-Policy'] = 'no-referrer'
            return resp

        signed_in_user = resolve_session(session.get(SESSION_TOKEN_KEY))
        invite = get_valid_invite(token)
        if invite is None:
            return _no_leak_response(
                render_template('_auth/invite.html', invalid=True, signed_in_user=signed_in_user),
                status=410,
            )

        remaining = invite.expires_at - datetime.utcnow()
        rem_minutes = max(1, int(remaining.total_seconds() // 60))
        rem_hours, rem_mins = divmod(rem_minutes, 60)
        expires_in = f"{rem_hours}h {rem_mins}m" if rem_hours else f"{rem_mins}m"

        error = None
        if request.method == 'POST':
            if signed_in_user is not None:
                error = "You are already signed in. Please sign out first (or use a private window) to register a new account."
            else:
                username = request.form.get('username', '')
                display_name = request.form.get('display_name', '')
                password = request.form.get('password', '')
                confirm_password = request.form.get('confirm_password', '')

                if password != confirm_password:
                    error = "Passwords do not match."
                else:
                    try:
                        new_user = accept_invite(
                            token,
                            username=username,
                            password=password,
                            display_name=display_name,
                            app=app,
                        )
                        raw_token = create_session(
                            new_user,
                            user_agent=request.headers.get('User-Agent'),
                        )
                        session[SESSION_TOKEN_KEY] = raw_token
                        login_user(new_user, remember=False)
                        resp = make_response(redirect('/'))
                        resp.headers['Cache-Control'] = 'no-store'
                        resp.headers['Referrer-Policy'] = 'no-referrer'
                        return resp
                    except UserError as exc:
                        error = str(exc)

        return _no_leak_response(render_template(
            '_auth/invite.html',
            invalid=False,
            invite=invite,
            expires_in=expires_in,
            signed_in_user=signed_in_user,
            token=token,
            error=error,
            username_value=request.form.get('username', ''),
            display_name_value=request.form.get('display_name', ''),
        ))

    @app.route('/logout', methods=['POST'], endpoint='auth_logout')
    def logout():
        raw_token = session.pop(SESSION_TOKEN_KEY, None)
        revoke_session(raw_token)
        logout_user()
        session.clear()
        return redirect(url_for('auth_login'))

    @app.route('/account', methods=['GET', 'POST'], endpoint='auth_account')
    def account():
        user = get_current_user()
        if user is None:
            return redirect(url_for('auth_login'))

        error = None
        success = None

        if request.method == 'POST':
            action = request.form.get('action', '')
            if action == 'profile':
                new_display = (request.form.get('display_name', '') or '').strip()[:128]
                user.display_name = new_display or user.username
                db.session.commit()
                success = "Display name updated."
            elif action == 'password':
                current_pw = request.form.get('current_password', '')
                new_pw = request.form.get('new_password', '')
                confirm_pw = request.form.get('confirm_password', '')
                if not verify_password(user.password_hash, current_pw):
                    error = "Current password is incorrect."
                elif new_pw != confirm_pw:
                    error = "New passwords do not match."
                else:
                    try:
                        change_password(
                            user,
                            new_pw,
                            keep_session_token=session.get(SESSION_TOKEN_KEY),
                        )
                        success = "Password updated. Other active sessions have been signed out."
                    except UserError as exc:
                        error = str(exc)
            elif action == 'pair_device':
                pair_code = request.form.get('pair_code', '')
                try:
                    paired = approve_device_pairing(user, pair_code)
                    success = f"Device '{paired.device_name}' paired and signed in as {user.username}."
                except UserError as exc:
                    error = str(exc)
            elif action == 'revoke_session':
                sid = request.form.get('session_id', '')
                try:
                    if revoke_session_by_id(user.id, int(sid)):
                        success = "Device session revoked."
                    else:
                        error = "Session not found."
                except (TypeError, ValueError):
                    error = "Invalid session ID."

        paths = get_user_paths(user, app=app, create=False)
        current_token = session.get(SESSION_TOKEN_KEY)
        current_token_hash = hash_session_token(current_token) if current_token else None
        active_sessions = list_user_sessions(user.id)
        prefill_pair_code = (request.args.get('pair_code', '') or '').strip()[:16]
        return render_template(
            '_auth/account.html',
            current_page='account',
            user=user,
            user_paths=paths,
            active_sessions=active_sessions,
            current_token_hash=current_token_hash,
            prefill_pair_code=prefill_pair_code,
            error=error,
            success=success,
            cfg=app.cfg,
        )
