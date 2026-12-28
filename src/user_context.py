"""user_context.py — Unified per-user identity, capabilities, and portable storage paths.

This module is the single contract that both built-in modules and external
extensions (like YouTube or WebSearch) use to ask:

  1. Who is the current authenticated user? (``get_current_user()``)
  2. What capabilities do they have? (``can_write_files``, ``can_edit_meta``,
     ``can_train_model``, ``can_view_task_manager``, etc.)
  3. Where do their portable personal files live on disk?
     - ``project_config/users/<username>/memory/``
     - ``project_config/users/<username>/models/universal_evaluator.pt``
     - ``project_config/users/<username>/modules/<module_name>/``
  4. Where does shared (non-user-specific) extension data live?
     - ``project_config/modules/<module_name>/``
  5. Which VFS folders and modules is this user allowed to access?

The capability interface is intentionally shared between real ``User`` rows and
the future ephemeral ``GuestPrincipal`` (for optional Admin-enabled public demo
mode) so no caller needs ad-hoc role switches.
"""
from __future__ import annotations

import dataclasses
import os
import re
from functools import wraps
from typing import Optional

from flask import abort, current_app, g, has_request_context
from flask_login import current_user as flask_login_current_user

from anagnorisis_core.storage.file_paths import (
    PathTraversalError,
    authorize_vfs_path,
    resolve_subpath,
)


# Usernames double as directory names under ``project_config/users/<username>/``
# so a user can easily spot and copy their personal data to another machine.
# Enforce strict lowercase ASCII filesystem-safe names.
USERNAME_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{1,31}$')

# Names reserved for system directories or special principals. Note that
# 'admin' itself is deliberately allowed so a person can name the first admin
# account 'admin' if they want to.
RESERVED_USERNAMES = frozenset({
    'system', '_shared', '_guests', 'guest', 'guests',
    'anonymous', 'anon', 'root', 'null', 'none', 'all',
})

# Built-in modules that every authenticated user can open (subject to their
# granted folders and capability checks). External/extra modules default to
# Admin-only unless they opt in with SUPPORTS_MULTI_USER = True AND Admin
# enables them for the user.
CORE_MULTI_USER_MODULES = frozenset({'files', 'images', 'music', 'text', 'videos', 'train'})


def validate_username(raw_username: str) -> str:
    """Normalize and validate a username for both auth and filesystem portability.

    Raises ``ValueError`` with a user-friendly message if invalid.
    """
    if not isinstance(raw_username, str):
        raise ValueError("Username is required.")
    username = raw_username.strip().lower()
    if not username:
        raise ValueError("Username is required.")
    if not USERNAME_RE.match(username):
        raise ValueError(
            "Username must be 2–32 characters, start with a letter or digit, "
            "and use only lowercase letters, digits, '-' or '_'."
        )
    if username in RESERVED_USERNAMES:
        raise ValueError(f"Username '{username}' is reserved.")
    return username


def normalize_root_url(raw_url: str) -> str:
    """Canonicalize a VFS folder root URL so permission comparisons are exact."""
    if not raw_url or not isinstance(raw_url, str):
        raise ValueError("Folder root URL is required.")
    url = raw_url.strip()
    if not url:
        raise ValueError("Folder root URL is required.")
    if '://' not in url:
        # Bare local filesystem path -> wrap as osfs://
        url = 'osfs://' + os.path.normpath(url)
    elif url.startswith('osfs://'):
        local = os.path.normpath(url[len('osfs://'):])
        url = 'osfs://' + local
    return url.rstrip('/') + '/'


# ---------------------------------------------------------------------------
# Future-ready Guest Principal (inactive until Admin enables guest demo mode)
# ---------------------------------------------------------------------------

class GuestPrincipal:
    """Ephemeral guest principal sharing the exact capability interface of User.

    NOT activated by default — reserved for the optional future Admin-enabled
    public demo mode. Guest ratings stay in ephemeral memory (never persisted to
    SQLite or ``project_config/users/``) and model training / disk writes are
    always disabled.
    """
    is_authenticated = True
    is_anonymous = False
    is_active = True
    is_admin = False
    is_guest = True
    is_ephemeral = True
    role = 'guest'

    can_manage_users = False
    can_write_files = False
    can_edit_meta = False
    can_view_task_manager = False
    can_view_logs = False
    can_manage_db = False
    can_train_model = False
    can_rate_files = True

    def __init__(self, guest_id: str, allowed_roots: list[str] | None = None):
        self.id = None
        self.username = f'guest_{guest_id}'
        self.display_name = 'Guest'
        self._guest_id = guest_id
        self.allowed_roots = list(allowed_roots or [])

    def get_id(self) -> str:
        return f'guest:{self._guest_id}'


# ---------------------------------------------------------------------------
# Portable per-user & shared module paths
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class UserPaths:
    """Filesystem locations for one user's personal data + shared module data."""
    username: str
    root: str
    memory: str
    models: str
    modules_root: str
    shared_modules_root: str

    @property
    def evaluator_model_path(self) -> str:
        return os.path.join(self.models, 'universal_evaluator.pt')

    def ensure_dirs(self) -> None:
        for path in (self.root, self.memory, self.models, self.modules_root):
            os.makedirs(path, exist_ok=True)

    def module_dir(self, module_name: str, *, create: bool = True) -> str:
        """Return this user's private storage directory for *module_name*.

        Lives under ``project_config/users/<username>/modules/<module_name>/``
        so copying a user's folder to another machine brings their extension
        state along automatically.
        """
        safe_name = _validate_module_folder_name(module_name)
        target = str(resolve_subpath(self.modules_root, safe_name))
        if create:
            os.makedirs(target, exist_ok=True)
        return target

    def shared_module_dir(self, module_name: str, *, create: bool = True) -> str:
        """Return the server-wide shared storage directory for *module_name*.

        Lives under ``project_config/modules/<module_name>/`` for non-user-specific
        data (e.g. crawled pages, downloaded YouTube channel link files, thumbnails).
        """
        safe_name = _validate_module_folder_name(module_name)
        target = str(resolve_subpath(self.shared_modules_root, safe_name))
        if create:
            os.makedirs(target, exist_ok=True)
        return target


_MODULE_DIR_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')


def _validate_module_folder_name(module_name: str) -> str:
    if not isinstance(module_name, str) or not _MODULE_DIR_RE.match(module_name):
        raise PathTraversalError(f"Invalid module directory name: {module_name!r}")
    return module_name


def get_project_config_dir(app=None) -> str:
    """Resolve the active ``project_config`` base directory for *app*."""
    if app is None:
        app = current_app._get_current_object()
    cfg = getattr(app, 'cfg', None)
    base = None
    if cfg is not None and hasattr(cfg, 'main'):
        base = (
            cfg.main.get('project_config_directory')
            if hasattr(cfg.main, 'get')
            else getattr(cfg.main, 'project_config_directory', None)
        )
    if not base:
        base = '/mnt/project_config'
    if not os.path.isabs(str(base)):
        root_folder = getattr(app, 'root_folder', os.getcwd())
        base = os.path.join(root_folder, str(base))
    return os.path.normpath(str(base))


def get_shared_module_dir(module_name: str, app=None, *, create: bool = True) -> str:
    """Return ``project_config/modules/<module_name>/`` for shared extension data."""
    base = get_project_config_dir(app)
    shared_root = os.path.join(base, 'modules')
    safe_name = _validate_module_folder_name(module_name)
    target = str(resolve_subpath(shared_root, safe_name))
    if create:
        os.makedirs(target, exist_ok=True)
    return target


def get_user_paths(user, app=None, *, create: bool = False) -> UserPaths:
    """Resolve portable personal directories for *user*."""
    base = get_project_config_dir(app)
    shared_modules = os.path.join(base, 'modules')
    if getattr(user, 'is_ephemeral', False):
        # Future guest sessions isolate into _guests/ so bots never pollute users/
        guest_slug = getattr(user, 'username', 'guest')
        root = str(resolve_subpath(os.path.join(base, '_guests'), guest_slug))
    else:
        username = validate_username(getattr(user, 'username', ''))
        root = str(resolve_subpath(os.path.join(base, 'users'), username))

    paths = UserPaths(
        username=getattr(user, 'username', ''),
        root=root,
        memory=os.path.join(root, 'memory'),
        models=os.path.join(root, 'models'),
        modules_root=os.path.join(root, 'modules'),
        shared_modules_root=shared_modules,
    )
    if create:
        paths.ensure_dirs()
    return paths


# ---------------------------------------------------------------------------
# Request / Socket.IO current-user helpers
# ---------------------------------------------------------------------------

def get_current_user():
    """Return the authenticated User for the active HTTP or Socket.IO request, or None."""
    if not has_request_context():
        return None
    cached = getattr(g, '_anag_current_user', None)
    if cached is not None:
        return cached
    try:
        if flask_login_current_user is not None and getattr(flask_login_current_user, 'is_authenticated', False):
            return flask_login_current_user._get_current_object()
    except Exception:
        pass
    return None


def get_current_user_id() -> Optional[int]:
    user = get_current_user()
    if user is None:
        return None
    return getattr(user, 'id', None)


def set_request_user(user) -> None:
    """Bind *user* onto ``flask.g`` for the remainder of the current request/event."""
    if has_request_context():
        g._anag_current_user = user


def user_has_capability(user, capability: str) -> bool:
    if user is None or not getattr(user, 'is_authenticated', False):
        return False
    return bool(getattr(user, capability, False))


def require_capability(capability: str, *, is_socket: bool = False):
    """Decorator enforcing a capability on a Flask route or Socket.IO event."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = get_current_user()
            if not user_has_capability(user, capability):
                if is_socket:
                    return {'error': 'Forbidden: admin permission required'}
                abort(403)
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def require_admin(is_socket: bool = False):
    """Shorthand decorator requiring an authenticated Admin user."""
    return require_capability('is_admin', is_socket=is_socket)


# ---------------------------------------------------------------------------
# Per-user folder and module authorization helpers
# ---------------------------------------------------------------------------

def get_server_global_roots(app, *, local_only: bool = False) -> list[str]:
    """Return all storage roots configured on the server itself (Admin ceiling)."""
    roots: list[str] = ['osfs:///mnt/media/']
    user_cfg = getattr(app, 'user_cfg', None)
    if user_cfg is not None and hasattr(user_cfg, 'servers'):
        for srv in (user_cfg.servers or ()):
            srv_url = srv.get('url') if hasattr(srv, 'get') else getattr(srv, 'url', None)
            if srv_url:
                try:
                    roots.append(normalize_root_url(str(srv_url)))
                except ValueError:
                    continue

    seen = set()
    unique: list[str] = []
    for r in roots:
        if local_only and not r.startswith('osfs://'):
            continue
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


def get_user_allowed_roots(
    app,
    user,
    *,
    module_scope: Optional[str] = None,
    local_only: bool = False,
    include_module_roots: bool = False,
) -> list[str]:
    """Return the exact VFS roots *user* is allowed to access.

    - Unauthenticated (``user is None``): ``[]`` (no access).
    - Admin: all server global roots (plus shared ``project_config/modules/`` if
      *include_module_roots* is True).
    - Future GuestPrincipal: its configured ``allowed_roots``.
    - Regular User: ONLY the folders explicitly granted in ``user_folder_permissions``
      (new users start with ``[]``). Each stored grant is re-validated against
      the server's own global roots (or shared ``project_config/modules/``) so a
      stale or corrupted DB row can never escape the server boundary.
    """
    if user is None or not getattr(user, 'is_authenticated', False):
        return []

    server_roots = get_server_global_roots(app, local_only=local_only)
    shared_modules_root = normalize_root_url(
        os.path.join(get_project_config_dir(app), 'modules')
    )
    ceiling_roots = list(server_roots)
    if shared_modules_root not in ceiling_roots:
        ceiling_roots.append(shared_modules_root)

    if getattr(user, 'is_admin', False):
        return ceiling_roots if include_module_roots else server_roots

    if getattr(user, 'is_guest', False):
        raw_grants = list(getattr(user, 'allowed_roots', ()) or ())
    else:
        from src.db_models import UserFolderPermission
        q = UserFolderPermission.query.filter_by(user_id=user.id)
        if module_scope:
            q = q.filter(UserFolderPermission.module_scope.in_(['all', module_scope]))
        raw_grants = [row.root_url for row in q.all()]

    allowed: list[str] = []
    seen = set()
    for raw in raw_grants:
        try:
            norm = normalize_root_url(raw)
        except ValueError:
            continue
        if local_only and not norm.startswith('osfs://'):
            continue
        if not include_module_roots and norm.startswith(shared_modules_root):
            # Keep shared module storage folders (e.g. YouTube channels, WebSearch
            # domains) separate from general media roots unless explicitly requested.
            continue
        # Re-verify every grant stays strictly inside the server's own ceiling roots
        try:
            authorize_vfs_path(norm, ceiling_roots, allow_hidden=False, require_local=local_only)
        except PathTraversalError:
            continue
        if norm not in seen:
            seen.add(norm)
            allowed.append(norm)
    return allowed


def path_allowed_for_user(
    app,
    user,
    raw_url: str,
    *,
    module_scope: Optional[str] = None,
    include_module_roots: bool = False,
) -> bool:
    """Return True iff *raw_url* sits inside one of *user*'s allowed roots."""
    roots = get_user_allowed_roots(
        app,
        user,
        module_scope=module_scope,
        include_module_roots=include_module_roots,
    )
    if not roots:
        return False
    try:
        authorize_vfs_path(raw_url, roots, allow_hidden=False)
        return True
    except PathTraversalError:
        return False


def get_allowed_module_names(app, user, all_module_names: list[str]) -> list[str]:
    """Filter *all_module_names* to the modules *user* is permitted to see/open."""
    if user is None or not getattr(user, 'is_authenticated', False):
        return []
    if getattr(user, 'is_admin', False):
        return list(all_module_names)

    multi_user_capable = getattr(app, 'multi_user_modules', set()) | set(CORE_MULTI_USER_MODULES)

    from src.db_models import UserModulePermission
    explicit = {}
    if getattr(user, 'id', None) is not None:
        for row in UserModulePermission.query.filter_by(user_id=user.id).all():
            explicit[row.module_name] = bool(row.enabled)

    visible: list[str] = []
    for name in all_module_names:
        if name == 'train' and not getattr(user, 'can_train_model', False):
            continue
        if name in CORE_MULTI_USER_MODULES:
            # Core modules are visible to standard users unless explicitly disabled by Admin
            if explicit.get(name, True):
                visible.append(name)
        else:
            # External/extra modules default to Admin-only unless they support multi-user
            # AND Admin explicitly enabled them for this user.
            if name in multi_user_capable and explicit.get(name, False):
                visible.append(name)
    return visible
