"""user_manager.py — Account lifecycle, Argon2id hashing, server-side sessions,
and automatic first-user Admin legacy data adoption.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import threading
from datetime import datetime, timedelta
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy import text as sql_text

from src.db_models import (
    DevicePairingCode,
    User,
    UserFolderPermission,
    UserInvite,
    UserModulePermission,
    UserSession,
    db,
)
from src.user_context import (
    get_project_config_dir,
    get_user_paths,
    normalize_root_url,
    validate_username,
)


class SetupAlreadyCompletedError(RuntimeError):
    """Raised if /setup is submitted after the first Admin account already exists."""


class UserError(ValueError):
    """Validation or lifecycle error safe to display directly in the UI."""


# OWASP-recommended Argon2id parameters (argon2-cffi defaults use Argon2id).
_PASSWORD_HASHER = PasswordHasher()

MIN_PASSWORD_LENGTH = 8
DEFAULT_SESSION_TTL_DAYS = 14
DEFAULT_DEVICE_SESSION_TTL_DAYS = 90
DEFAULT_INVITE_TTL_HOURS = 24
DEFAULT_DEVICE_PAIRING_TTL_MINUTES = 10
_LAST_SEEN_TOUCH_INTERVAL = timedelta(minutes=5)

# Unambiguous uppercase alphabet for TV pairing codes (no 0/O, 1/I/L).
_PAIRING_ALPHABET = '23456789ABCDEFGHJKMNPQRSTUVWXYZ'

_SETUP_LOCK = threading.Lock()
_INVITE_LOCK = threading.Lock()
_PAIRING_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Password & session-token cryptography (zero custom primitives)
# ---------------------------------------------------------------------------

def validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise UserError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > 256:
        raise UserError("Password is too long (maximum 256 characters).")
    return password


def hash_password(password: str) -> str:
    validate_password(password)
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    if not password_hash or not isinstance(password, str):
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_password_rehash(password_hash: str) -> bool:
    try:
        return _PASSWORD_HASHER.check_needs_rehash(password_hash)
    except Exception:
        return False


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# User queries & lifecycle
# ---------------------------------------------------------------------------

def has_any_users() -> bool:
    """Return True if at least one user account exists in the database."""
    try:
        return db.session.query(User.id).first() is not None
    except Exception:
        return False


def get_user_by_id(user_id: int) -> Optional[User]:
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def get_user_by_username(username: str) -> Optional[User]:
    if not isinstance(username, str):
        return None
    norm = username.strip().lower()
    if not norm:
        return None
    return User.query.filter_by(username=norm).first()


def list_users() -> list[User]:
    return User.query.order_by(User.id.asc()).all()


def create_user(
    username: str,
    password: str,
    *,
    role: str = 'user',
    display_name: Optional[str] = None,
    app=None,
) -> User:
    """Create a new permanent user account and initialize their portable folder."""
    try:
        clean_username = validate_username(username)
    except ValueError as exc:
        raise UserError(str(exc)) from exc

    if role not in ('admin', 'user'):
        raise UserError("Role must be 'admin' or 'user'.")

    pw_hash = hash_password(password)

    if User.query.filter_by(username=clean_username).first() is not None:
        raise UserError(f"Username '{clean_username}' is already taken.")

    clean_display = (display_name or '').strip()[:128] or clean_username

    user = User(
        username=clean_username,
        display_name=clean_display,
        password_hash=pw_hash,
        role=role,
        is_active_flag=True,
    )
    db.session.add(user)
    db.session.commit()

    # Create project_config/users/<username>/{memory,models,modules}
    get_user_paths(user, app=app, create=True)
    return user


def create_initial_admin(
    username: str,
    password: str,
    *,
    display_name: Optional[str] = None,
    app=None,
) -> User:
    """Create the first account (always Admin) and adopt all legacy project data.

    Protected by a process lock and a DB check so concurrent POSTs to /setup
    cannot create two admins.
    """
    with _SETUP_LOCK:
        if has_any_users():
            raise SetupAlreadyCompletedError("Initial setup has already been completed.")

        admin = create_user(
            username=username,
            password=password,
            role='admin',
            display_name=display_name,
            app=app,
        )
        adopt_legacy_data(admin, app=app)
        return admin


def authenticate_user(username: str, password: str) -> Optional[User]:
    """Verify credentials and return the active User, or None on failure."""
    user = get_user_by_username(username)
    if user is None or not user.is_active:
        # Run a dummy Argon2 verify so invalid-username responses take similar time.
        try:
            _PASSWORD_HASHER.verify(
                "$argon2id$v=19$m=65536,t=3,p=4$c2FsdHlzYWx0c2FsdA$0000000000000000000000000000000000000000000",
                password or "",
            )
        except Exception:
            pass
        return None

    if not verify_password(user.password_hash, password):
        return None

    # Transparently upgrade hash if Argon2 parameters were tightened in a newer release
    if needs_password_rehash(user.password_hash):
        user.password_hash = _PASSWORD_HASHER.hash(password)
        db.session.commit()

    return user


def change_password(user: User, new_password: str, *, keep_session_token: Optional[str] = None) -> None:
    """Update *user*'s password hash and revoke other active sessions."""
    user.password_hash = hash_password(new_password)
    db.session.commit()
    revoke_all_user_sessions(user.id, except_raw_token=keep_session_token)


def set_user_active(user: User, active: bool) -> None:
    """Enable or disable *user*, refusing to lock out the last active admin."""
    if not active and user.is_admin:
        other_admins = User.query.filter(
            User.role == 'admin',
            User.is_active_flag.is_(True),
            User.id != user.id,
        ).count()
        if other_admins == 0:
            raise UserError("Cannot disable the last active administrator account.")
    user.is_active_flag = bool(active)
    db.session.commit()
    if not active:
        revoke_all_user_sessions(user.id)


def delete_user(user_id: int) -> None:
    """Delete a user account, sessions, permissions, and per-user library rows.

    Personal files under ``project_config/users/<username>/`` are left on disk
    by default so an admin does not accidentally destroy a user's memories.
    """
    user = get_user_by_id(user_id)
    if user is None:
        raise UserError("User not found.")
    if user.is_admin:
        other_admins = User.query.filter(
            User.role == 'admin',
            User.is_active_flag.is_(True),
            User.id != user.id,
        ).count()
        if other_admins == 0:
            raise UserError("Cannot delete the last active administrator account.")

    revoke_all_user_sessions(user.id)
    UserFolderPermission.query.filter_by(user_id=user.id).delete()
    UserModulePermission.query.filter_by(user_id=user.id).delete()
    # Detach invite audit links explicitly (SQLite may not enforce ON DELETE SET NULL)
    UserInvite.query.filter_by(created_by_user_id=user.id).update({'created_by_user_id': None})
    UserInvite.query.filter_by(used_by_user_id=user.id).update({'used_by_user_id': None})
    DevicePairingCode.query.filter_by(approved_by_user_id=user.id).delete()

    # Remove per-user rows from any library table carrying a user_id column
    for table_name, table in db.Model.metadata.tables.items():
        if table_name in ('users', 'user_sessions', 'user_invites', 'device_pairing_codes', 'user_folder_permissions', 'user_module_permissions'):
            continue
        if 'user_id' in table.c:
            db.session.execute(table.delete().where(table.c.user_id == user.id))

    db.session.delete(user)
    db.session.commit()


# ---------------------------------------------------------------------------
# Single-use, time-limited (24h) registration invites
# ---------------------------------------------------------------------------

def create_invite(
    *,
    created_by_user_id: Optional[int] = None,
    role: str = 'user',
    note: Optional[str] = None,
    ttl_hours: float = DEFAULT_INVITE_TTL_HOURS,
) -> tuple[UserInvite, str]:
    """Create a single-use invite link valid for *ttl_hours* (default 24h).

    Returns ``(invite_row, raw_token)``. Only the SHA-256 hash of ``raw_token``
    is persisted in the database, so the caller should display the invite link
    once for the Admin to copy and share.
    """
    if role not in ('user', 'admin'):
        raise UserError("Role must be 'admin' or 'user'.")
    if ttl_hours <= 0:
        raise UserError("Invite expiration must be positive.")

    raw_token = secrets.token_urlsafe(32)
    now = datetime.utcnow()
    clean_note = (note or '').strip()[:128] or None

    invite = UserInvite(
        token_hash=hash_session_token(raw_token),
        role=role,
        note=clean_note,
        created_by_user_id=created_by_user_id,
        created_at=now,
        expires_at=now + timedelta(hours=ttl_hours),
        revoked=False,
    )
    db.session.add(invite)
    db.session.commit()
    return invite, raw_token


def get_valid_invite(raw_token: Optional[str]) -> Optional[UserInvite]:
    """Return the matching ``UserInvite`` if it is active, unused, and unexpired."""
    if not raw_token or not isinstance(raw_token, str):
        return None
    token_hash = hash_session_token(raw_token.strip())
    invite = UserInvite.query.filter_by(token_hash=token_hash).first()
    if invite is None:
        return None
    if invite.revoked or invite.used_at is not None:
        return None
    if invite.expires_at <= datetime.utcnow():
        return None
    return invite


def accept_invite(
    raw_token: str,
    *,
    username: str,
    password: str,
    display_name: Optional[str] = None,
    app=None,
) -> User:
    """Redeem a valid invite link and create the invited user's account atomically.

    Guarded by ``_INVITE_LOCK`` so concurrent submissions of the same invite
    link cannot register two accounts.
    """
    with _INVITE_LOCK:
        invite = get_valid_invite(raw_token)
        if invite is None:
            raise UserError("This invite link is invalid, expired, or has already been used.")

        try:
            clean_username = validate_username(username)
        except ValueError as exc:
            raise UserError(str(exc)) from exc

        pw_hash = hash_password(password)

        if User.query.filter_by(username=clean_username).first() is not None:
            raise UserError(f"Username '{clean_username}' is already taken.")

        clean_display = (display_name or '').strip()[:128] or clean_username

        user = User(
            username=clean_username,
            display_name=clean_display,
            password_hash=pw_hash,
            role=invite.role,
            is_active_flag=True,
        )
        db.session.add(user)
        db.session.flush()

        invite.used_at = datetime.utcnow()
        invite.used_by_user_id = user.id
        db.session.commit()

        # Initialize portable directory project_config/users/<username>/{memory,models,modules}
        get_user_paths(user, app=app, create=True)
        return user


def list_active_invites() -> list[UserInvite]:
    """Return all currently usable (unrevoked, unused, unexpired) invites, newest first."""
    now = datetime.utcnow()
    return (
        UserInvite.query
        .filter(
            UserInvite.revoked.is_(False),
            UserInvite.used_at.is_(None),
            UserInvite.expires_at > now,
        )
        .order_by(UserInvite.created_at.desc())
        .all()
    )


def revoke_invite(invite_id: int) -> None:
    """Permanently revoke an invite so its link can no longer be redeemed."""
    invite = db.session.get(UserInvite, int(invite_id))
    if invite is None:
        raise UserError("Invite not found.")
    invite.revoked = True
    db.session.commit()


# ---------------------------------------------------------------------------
# Server-side sessions (256-bit random tokens, instant revocation)
# ---------------------------------------------------------------------------

def create_session(
    user: User,
    *,
    user_agent: Optional[str] = None,
    ttl_days: int = DEFAULT_SESSION_TTL_DAYS,
) -> str:
    """Create a DB-backed session and return the raw 256-bit bearer token."""
    raw_token = secrets.token_urlsafe(32)
    now = datetime.utcnow()
    sess = UserSession(
        token_hash=hash_session_token(raw_token),
        user_id=user.id,
        created_at=now,
        expires_at=now + timedelta(days=ttl_days),
        last_seen_at=now,
        user_agent=(user_agent or '')[:256] or None,
    )
    user.last_login_at = now
    db.session.add(sess)
    db.session.commit()
    return raw_token


def resolve_session(raw_token: Optional[str]) -> Optional[User]:
    """Validate a raw session token from the Flask cookie and return the active User."""
    if not raw_token or not isinstance(raw_token, str):
        return None
    token_hash = hash_session_token(raw_token)
    sess = UserSession.query.filter_by(token_hash=token_hash).first()
    if sess is None:
        return None

    now = datetime.utcnow()
    if sess.expires_at <= now:
        db.session.delete(sess)
        db.session.commit()
        return None

    user = db.session.get(User, sess.user_id)
    if user is None or not user.is_active:
        db.session.delete(sess)
        db.session.commit()
        return None

    if now - sess.last_seen_at >= _LAST_SEEN_TOUCH_INTERVAL:
        sess.last_seen_at = now
        db.session.commit()

    return user


def revoke_session(raw_token: Optional[str]) -> None:
    if not raw_token:
        return
    token_hash = hash_session_token(raw_token)
    UserSession.query.filter_by(token_hash=token_hash).delete()
    db.session.commit()


def revoke_all_user_sessions(user_id: int, *, except_raw_token: Optional[str] = None) -> None:
    q = UserSession.query.filter_by(user_id=user_id)
    if except_raw_token:
        keep_hash = hash_session_token(except_raw_token)
        q = q.filter(UserSession.token_hash != keep_hash)
    q.delete(synchronize_session=False)
    db.session.commit()


def list_user_sessions(user_id: int) -> list[UserSession]:
    """Return active (unexpired) sessions for *user_id*, newest first."""
    now = datetime.utcnow()
    return (
        UserSession.query
        .filter(
            UserSession.user_id == int(user_id),
            UserSession.expires_at > now,
        )
        .order_by(UserSession.last_seen_at.desc())
        .all()
    )


def revoke_session_by_id(user_id: int, session_id: int) -> bool:
    """Revoke a specific session owned by *user_id* (used on /account)."""
    deleted = (
        UserSession.query
        .filter_by(id=int(session_id), user_id=int(user_id))
        .delete()
    )
    db.session.commit()
    return bool(deleted)


# ---------------------------------------------------------------------------
# TV / Device Code Pairing (YouTube-TV style 6-char code approval)
# ---------------------------------------------------------------------------

def format_user_code(raw_code: str) -> str:
    """Format a 6-character code like ``K4M9XP`` as ``K4M-9XP`` for TV display."""
    cleaned = normalize_user_code(raw_code)
    if len(cleaned) == 6:
        return f"{cleaned[:3]}-{cleaned[3:]}"
    return cleaned


def normalize_user_code(raw_code: str) -> str:
    """Strip spaces/hyphens and uppercase a user-entered pairing code."""
    if not isinstance(raw_code, str):
        return ''
    return ''.join(ch for ch in raw_code.upper() if ch.isalnum())


def _prune_expired_pairings() -> None:
    now = datetime.utcnow()
    DevicePairingCode.query.filter(
        (DevicePairingCode.expires_at <= now) | (DevicePairingCode.consumed_at.isnot(None))
    ).delete(synchronize_session=False)


def start_device_pairing(
    device_name: Optional[str] = None,
    *,
    ttl_minutes: int = DEFAULT_DEVICE_PAIRING_TTL_MINUTES,
) -> tuple[DevicePairingCode, str]:
    """Create a pending device pairing code and return ``(row, raw_device_code)``.

    The TV keeps ``raw_device_code`` privately for polling and displays
    ``format_user_code(row.user_code)`` on screen.
    """
    clean_name = (device_name or 'TV / External Client').strip()[:128] or 'TV / External Client'
    now = datetime.utcnow()

    with _PAIRING_LOCK:
        _prune_expired_pairings()
        user_code = None
        for _ in range(20):
            candidate = ''.join(secrets.choice(_PAIRING_ALPHABET) for _ in range(6))
            if DevicePairingCode.query.filter_by(user_code=candidate).first() is None:
                user_code = candidate
                break
        if user_code is None:
            raise UserError("Could not allocate a pairing code; please try again.")

        raw_device_code = secrets.token_urlsafe(32)
        row = DevicePairingCode(
            device_code_hash=hash_session_token(raw_device_code),
            user_code=user_code,
            device_name=clean_name,
            created_at=now,
            expires_at=now + timedelta(minutes=ttl_minutes),
        )
        db.session.add(row)
        db.session.commit()
        return row, raw_device_code


def approve_device_pairing(
    user: User,
    raw_user_code: str,
    *,
    ttl_days: int = DEFAULT_DEVICE_SESSION_TTL_DAYS,
) -> DevicePairingCode:
    """Approve a pending TV/device pairing code on behalf of *user*."""
    code = normalize_user_code(raw_user_code)
    if len(code) != 6:
        raise UserError("Please enter the 6-character pairing code shown on your device.")

    now = datetime.utcnow()
    with _PAIRING_LOCK:
        row = DevicePairingCode.query.filter_by(user_code=code).first()
        if row is None or row.expires_at <= now or row.consumed_at is not None:
            raise UserError("Pairing code is invalid or expired. Request a new code on your device.")
        if row.approved_at is not None:
            raise UserError("This pairing code has already been approved.")

        label = row.device_name or 'Paired Device'
        token = create_session(
            user,
            user_agent=f"Paired Device: {label}",
            ttl_days=ttl_days,
        )
        row.approved_by_user_id = user.id
        row.approved_at = now
        row.issued_token = token
        db.session.commit()
        return row


def poll_device_pairing(raw_device_code: Optional[str]) -> tuple[str, Optional[str], Optional[User]]:
    """Poll pairing status using the device's secret ``device_code``.

    Returns ``(status, bearer_token, user)`` where status is one of:
    ``'pending'``, ``'approved'``, or ``'expired'``.
    On ``'approved'``, the token is cleared from the pairing table immediately so
    it can only be retrieved once.
    """
    if not raw_device_code or not isinstance(raw_device_code, str):
        return ('expired', None, None)

    code_hash = hash_session_token(raw_device_code.strip())
    now = datetime.utcnow()

    with _PAIRING_LOCK:
        row = DevicePairingCode.query.filter_by(device_code_hash=code_hash).first()
        if row is None or row.expires_at <= now or row.consumed_at is not None:
            return ('expired', None, None)
        if row.approved_at is None or not row.issued_token:
            return ('pending', None, None)

        token = row.issued_token
        user = db.session.get(User, row.approved_by_user_id) if row.approved_by_user_id else None
        row.issued_token = None
        row.consumed_at = now
        db.session.commit()

        if user is None or not user.is_active:
            revoke_session(token)
            return ('expired', None, None)

        return ('approved', token, user)


def purge_expired_sessions() -> int:
    count = UserSession.query.filter(UserSession.expires_at <= datetime.utcnow()).delete()
    db.session.commit()
    return count


# ---------------------------------------------------------------------------
# Folder & module permissions (Admin CRUD)
# ---------------------------------------------------------------------------

def set_user_folder_permissions(
    user_id: int,
    root_urls: list[str],
    *,
    module_scope: str = 'all',
) -> list[str]:
    """Replace *user_id*'s granted folders for *module_scope* with *root_urls*."""
    cleaned: list[str] = []
    seen = set()
    for raw in root_urls or []:
        if not raw or not str(raw).strip():
            continue
        norm = normalize_root_url(str(raw))
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)

    UserFolderPermission.query.filter_by(
        user_id=user_id, module_scope=module_scope
    ).delete()
    for norm in cleaned:
        db.session.add(UserFolderPermission(
            user_id=user_id,
            root_url=norm,
            module_scope=module_scope,
        ))
    db.session.commit()
    return cleaned


def get_user_folder_permissions(user_id: int, *, module_scope: Optional[str] = None) -> list[dict]:
    q = UserFolderPermission.query.filter_by(user_id=user_id)
    if module_scope:
        q = q.filter_by(module_scope=module_scope)
    rows = q.order_by(UserFolderPermission.root_url.asc()).all()
    return [{'root_url': r.root_url, 'module_scope': r.module_scope} for r in rows]


def set_user_module_permissions(user_id: int, modules_enabled: dict[str, bool]) -> None:
    """Persist per-user module enable/disable flags."""
    UserModulePermission.query.filter_by(user_id=user_id).delete()
    for mod_name, enabled in (modules_enabled or {}).items():
        if not mod_name:
            continue
        db.session.add(UserModulePermission(
            user_id=user_id,
            module_name=str(mod_name),
            enabled=bool(enabled),
        ))
    db.session.commit()


def get_user_module_permissions(user_id: int) -> dict[str, bool]:
    rows = UserModulePermission.query.filter_by(user_id=user_id).all()
    return {r.module_name: bool(r.enabled) for r in rows}


# ---------------------------------------------------------------------------
# Legacy single-user -> first Admin user adoption
# ---------------------------------------------------------------------------

def _merge_dir_into(src_dir: str, dst_dir: str) -> int:
    """Move everything inside *src_dir* into *dst_dir* without clobbering newer files."""
    if not os.path.isdir(src_dir):
        return 0
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return 0

    os.makedirs(dst_dir, exist_ok=True)
    moved = 0
    for root, dirs, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == '.' else os.path.join(dst_dir, rel)
        os.makedirs(target_root, exist_ok=True)
        for fname in files:
            src_path = os.path.join(root, fname)
            dst_path = os.path.join(target_root, fname)
            if not os.path.exists(dst_path):
                shutil.move(src_path, dst_path)
                moved += 1
    # Clean up empty legacy directories (leave any untouched files alone)
    for root, dirs, files in os.walk(src_dir, topdown=False):
        try:
            if not os.listdir(root):
                os.rmdir(root)
        except OSError:
            pass
    return moved


def adopt_legacy_data(admin_user: User, app=None) -> dict:
    """Assign all pre-existing single-user data to the newly created first Admin.

    1. Moves legacy ``project_config/memory/`` -> ``project_config/users/<admin>/memory/``.
    2. Moves legacy ``project_config/models/`` -> ``project_config/users/<admin>/models/``.
    3. Reassigns any existing library rows to ``admin_user.id`` (handles both
       NULL and legacy default user_id=1 rows).
    4. Keeps ``project_config/cache/`` and ``project_config/modules/`` untouched
       because embeddings, descriptions, and shared extension assets are shared.
    """
    base = get_project_config_dir(app)
    paths = get_user_paths(admin_user, app=app, create=True)

    legacy_memory = os.path.join(base, 'memory')
    legacy_models = os.path.join(base, 'models')

    moved_memory = _merge_dir_into(legacy_memory, paths.memory)
    moved_models = _merge_dir_into(legacy_models, paths.models)

    # Reassign any pre-existing library rows (NULL or mismatched id) to the first admin
    db_tables_updated = 0
    for table_name, table in db.Model.metadata.tables.items():
        if table_name in ('users', 'user_sessions', 'user_invites', 'user_folder_permissions', 'user_module_permissions'):
            continue
        if 'user_id' not in table.c:
            continue
        res = db.session.execute(
            sql_text(f'UPDATE "{table_name}" SET user_id = :uid WHERE user_id IS NULL OR user_id != :uid'),
            {'uid': admin_user.id},
        )
        if res.rowcount and res.rowcount > 0:
            db_tables_updated += res.rowcount
    db.session.commit()

    print(
        f"[MultiUser] Adopted legacy data for initial admin '{admin_user.username}': "
        f"{moved_memory} memory files, {moved_models} model files, {db_tables_updated} DB rows."
    )

    # Now that User #1 exists and legacy files are in place, kick off the
    # deferred DB-ratings -> memory migration if MemorySystem is attached.
    if app is not None and getattr(app, 'memory_system', None) is not None and getattr(app, 'task_manager', None) is not None:
        app.task_manager.submit(
            f'Migrate DB ratings to memory ({admin_user.username})',
            app.memory_system.migrate_db_ratings_to_memory,
        )

    return {
        'moved_memory_files': moved_memory,
        'moved_model_files': moved_models,
        'db_rows_updated': db_tables_updated,
    }
