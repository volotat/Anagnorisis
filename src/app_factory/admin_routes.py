"""admin_routes.py — Admin-only user management, folder-tree permission picker,
and extra-module access control.
"""
from __future__ import annotations

import os
from datetime import datetime
import fs
from flask import abort, jsonify, redirect, render_template, request, session, url_for

from anagnorisis_core.storage.file_paths import PathTraversalError, authorize_vfs_path
from src.user_context import (
    CORE_MULTI_USER_MODULES,
    get_current_user,
    get_project_config_dir,
    get_server_global_roots,
    normalize_root_url,
)
from src.user_manager import (
    DEFAULT_INVITE_TTL_HOURS,
    UserError,
    change_password,
    create_invite,
    delete_user,
    get_user_by_id,
    get_user_folder_permissions,
    get_user_module_permissions,
    list_active_invites,
    list_users,
    revoke_all_user_sessions,
    revoke_invite,
    set_user_active,
    set_user_folder_permissions,
    set_user_module_permissions,
)


def _list_immediate_subfolders(root_url: str, *, max_entries: int = 200) -> list[dict]:
    """List non-hidden immediate child directories inside *root_url* for the Admin picker."""
    norm = normalize_root_url(root_url)
    results: list[dict] = []

    if norm.startswith('osfs://'):
        local_dir = norm[len('osfs://'):]
        if not os.path.isdir(local_dir):
            return []
        try:
            entries = sorted(os.scandir(local_dir), key=lambda e: e.name.casefold())
        except OSError:
            return []
        for entry in entries:
            if len(results) >= max_entries:
                break
            if entry.name.startswith('.'):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    child_url = normalize_root_url('osfs://' + entry.path)
                    results.append({'name': entry.name, 'url': child_url})
            except OSError:
                continue
        return results

    # Remote PyFilesystem2 root (WebDAV/SMB/SFTP/S3)
    try:
        with fs.open_fs(norm) as remote_fs:
            entries = sorted(remote_fs.scandir('/', namespaces=['basic']), key=lambda i: i.name.casefold())
            for info in entries:
                if len(results) >= max_entries:
                    break
                if info.name.startswith('.') or not info.is_dir:
                    continue
                child_url = norm.rstrip('/') + '/' + info.name.strip('/') + '/'
                results.append({'name': info.name, 'url': child_url})
    except Exception as exc:
        print(f"[Admin] Could not browse remote root {norm}: {exc}")
    return results


def _get_browsable_top_roots(app) -> list[dict]:
    """Return top-level roots Admin can pick subfolders from (media + shared extensions)."""
    items: list[dict] = []
    seen = set()

    # 1. Configured media servers (Local /mnt/media plus any remote servers)
    user_cfg = getattr(app, 'user_cfg', None)
    if user_cfg is not None and hasattr(user_cfg, 'servers'):
        for srv in (user_cfg.servers or ()):
            name = (srv.get('name') if hasattr(srv, 'get') else getattr(srv, 'name', None)) or 'Storage'
            url = srv.get('url') if hasattr(srv, 'get') else getattr(srv, 'url', None)
            if not url:
                continue
            try:
                norm = normalize_root_url(str(url))
            except ValueError:
                continue
            if norm not in seen:
                seen.add(norm)
                items.append({'label': f"{name} ({norm})", 'url': norm, 'kind': 'media'})

    for r in get_server_global_roots(app):
        if r not in seen:
            seen.add(r)
            items.append({'label': f"Local Media ({r})", 'url': r, 'kind': 'media'})

    # 2. Shared extension storage under project_config/modules/ (e.g. YouTube, WebSearch)
    shared_mod_dir = os.path.join(get_project_config_dir(app), 'modules')
    if os.path.isdir(shared_mod_dir):
        try:
            for entry in sorted(os.scandir(shared_mod_dir), key=lambda e: e.name.casefold()):
                if entry.name.startswith('.') or not entry.is_dir(follow_symlinks=False):
                    continue
                norm = normalize_root_url('osfs://' + entry.path)
                if norm not in seen:
                    seen.add(norm)
                    items.append({
                        'label': f"Extension: {entry.name}",
                        'url': norm,
                        'kind': 'module',
                        'module_name': entry.name,
                    })
        except OSError:
            pass

    return items


def register_admin_routes(app) -> None:
    """Register Admin-only user & permission management routes on *app*."""

    def _ceiling_roots() -> list[str]:
        roots = list(get_server_global_roots(app))
        shared_mod = normalize_root_url(os.path.join(get_project_config_dir(app), 'modules'))
        if shared_mod not in roots:
            roots.append(shared_mod)
        return roots

    @app.route('/admin', methods=['GET'], endpoint='admin_panel')
    @app.admin_required
    def admin_panel():
        users = list_users()
        user_rows = []
        for u in users:
            folders = get_user_folder_permissions(u.id)
            mods = get_user_module_permissions(u.id)
            user_rows.append({
                'user': u,
                'folder_count': len(folders),
                'folders': [f['root_url'] for f in folders],
                'modules': mods,
            })

        now = datetime.utcnow()
        invite_rows = []
        for inv in list_active_invites():
            rem_mins = max(1, int((inv.expires_at - now).total_seconds() // 60))
            rem_h, rem_m = divmod(rem_mins, 60)
            invite_rows.append({
                'invite': inv,
                'expires_in': f"{rem_h}h {rem_m}m" if rem_h else f"{rem_m}m",
            })

        # Pop one-time newly created invite URL from the session so the raw key
        # never appears in query parameters or browser history.
        created_invite = session.pop('_created_invite', None)

        return render_template(
            '_admin/panel.html',
            current_page='admin',
            user_rows=user_rows,
            invite_rows=invite_rows,
            created_invite=created_invite,
            invite_ttl_hours=DEFAULT_INVITE_TTL_HOURS,
            error=request.args.get('error'),
            success=request.args.get('success'),
            cfg=app.cfg,
        )

    @app.route('/admin/invites/create', methods=['POST'], endpoint='admin_create_invite')
    @app.admin_required
    def admin_create_invite():
        note = request.form.get('note', '')
        role = request.form.get('role', 'user')
        if role not in ('user', 'admin'):
            role = 'user'
        current = get_current_user()
        try:
            invite, raw_token = create_invite(
                created_by_user_id=current.id if current is not None else None,
                role=role,
                note=note,
                ttl_hours=DEFAULT_INVITE_TTL_HOURS,
            )
            invite_url = url_for('auth_invite', token=raw_token, _external=True)
            session['_created_invite'] = {
                'url': invite_url,
                'role': invite.role,
                'note': invite.note,
                'expires_at': invite.expires_at.strftime('%Y-%m-%d %H:%M UTC'),
            }
            return redirect(url_for('admin_panel'))
        except UserError as exc:
            return redirect(url_for('admin_panel', error=str(exc)))

    @app.route('/admin/invites/<int:invite_id>/revoke', methods=['POST'], endpoint='admin_revoke_invite')
    @app.admin_required
    def admin_revoke_invite(invite_id):
        try:
            revoke_invite(invite_id)
            return redirect(url_for('admin_panel', success="Invite link revoked."))
        except UserError as exc:
            return redirect(url_for('admin_panel', error=str(exc)))

    @app.route('/admin/users/<int:user_id>/toggle-active', methods=['POST'], endpoint='admin_toggle_active')
    @app.admin_required
    def admin_toggle_active(user_id):
        target = get_user_by_id(user_id)
        if target is None:
            abort(404)
        try:
            set_user_active(target, not target.is_active)
            state = 'enabled' if target.is_active else 'disabled'
            return redirect(url_for('admin_panel', success=f"User '{target.username}' {state}."))
        except UserError as exc:
            return redirect(url_for('admin_panel', error=str(exc)))

    @app.route('/admin/users/<int:user_id>/reset-password', methods=['POST'], endpoint='admin_reset_password')
    @app.admin_required
    def admin_reset_password(user_id):
        target = get_user_by_id(user_id)
        if target is None:
            abort(404)
        new_pw = request.form.get('new_password', '')
        try:
            change_password(target, new_pw)
            return redirect(url_for(
                'admin_panel',
                success=f"Password reset for '{target.username}' and all active sessions signed out.",
            ))
        except UserError as exc:
            return redirect(url_for('admin_panel', error=str(exc)))

    @app.route('/admin/users/<int:user_id>/logout', methods=['POST'], endpoint='admin_force_logout')
    @app.admin_required
    def admin_force_logout(user_id):
        target = get_user_by_id(user_id)
        if target is None:
            abort(404)
        revoke_all_user_sessions(target.id)
        return redirect(url_for('admin_panel', success=f"Signed out all sessions for '{target.username}'."))

    @app.route('/admin/users/<int:user_id>/delete', methods=['POST'], endpoint='admin_delete_user')
    @app.admin_required
    def admin_delete_user(user_id):
        current = get_current_user()
        if current is not None and current.id == user_id:
            return redirect(url_for('admin_panel', error="You cannot delete your own currently signed-in account."))
        try:
            target = get_user_by_id(user_id)
            uname = target.username if target else str(user_id)
            delete_user(user_id)
            return redirect(url_for(
                'admin_panel',
                success=f"Deleted user '{uname}' (personal folder on disk was kept safe).",
            ))
        except UserError as exc:
            return redirect(url_for('admin_panel', error=str(exc)))

    @app.route('/admin/users/<int:user_id>/permissions', methods=['GET', 'POST'], endpoint='admin_user_permissions')
    @app.admin_required
    def admin_user_permissions(user_id):
        target = get_user_by_id(user_id)
        if target is None:
            abort(404)

        all_extensions = sorted(getattr(app, 'extension_names', []))
        multi_user_capable = getattr(app, 'multi_user_modules', set()) | set(CORE_MULTI_USER_MODULES)
        extra_extensions = [m for m in all_extensions if m not in CORE_MULTI_USER_MODULES]

        error = request.args.get('error')
        success = request.args.get('success')

        if request.method == 'POST':
            ceiling = _ceiling_roots()
            submitted_roots = request.form.getlist('folder_roots')
            validated_roots: list[str] = []
            for raw in submitted_roots:
                raw = (raw or '').strip()
                if not raw:
                    continue
                try:
                    norm = normalize_root_url(raw)
                    authorize_vfs_path(norm, ceiling, allow_hidden=False)
                    validated_roots.append(norm)
                except (ValueError, PathTraversalError) as exc:
                    error = f"Skipped invalid folder '{raw}': {exc}"

            set_user_folder_permissions(target.id, validated_roots, module_scope='all')

            # Save per-user module enable/disable toggles
            mod_flags: dict[str, bool] = {}
            for m in sorted(CORE_MULTI_USER_MODULES):
                if m in all_extensions:
                    mod_flags[m] = request.form.get(f'mod_{m}') == '1'
            for m in extra_extensions:
                if m in multi_user_capable:
                    mod_flags[m] = request.form.get(f'mod_{m}') == '1'
            set_user_module_permissions(target.id, mod_flags)

            if not error:
                success = f"Saved permissions for '{target.username}' ({len(validated_roots)} folder(s))."

        granted_folders = [f['root_url'] for f in get_user_folder_permissions(target.id)]
        mod_perms = get_user_module_permissions(target.id)
        top_roots = _get_browsable_top_roots(app)

        return render_template(
            '_admin/permissions.html',
            current_page='admin',
            target=target,
            granted_folders=granted_folders,
            top_roots=top_roots,
            core_modules=[m for m in sorted(CORE_MULTI_USER_MODULES) if m in all_extensions],
            extra_modules=[
                {'name': m, 'supported': m in multi_user_capable}
                for m in extra_extensions
            ],
            mod_perms=mod_perms,
            error=error,
            success=success,
            cfg=app.cfg,
        )

    @app.route('/admin/api/browse-folders', methods=['GET'], endpoint='admin_browse_folders')
    @app.admin_required
    def admin_browse_folders():
        """Return immediate child folders under *root* (Admin-only folder tree picker)."""
        root_url = request.args.get('root', '').strip()
        if not root_url:
            return jsonify({'folders': []})
        ceiling = _ceiling_roots()
        try:
            norm = normalize_root_url(root_url)
            authorize_vfs_path(norm, ceiling, allow_hidden=False)
        except (ValueError, PathTraversalError):
            return jsonify({'error': 'Forbidden root'}), 403
        return jsonify({'root': norm, 'folders': _list_immediate_subfolders(norm)})
