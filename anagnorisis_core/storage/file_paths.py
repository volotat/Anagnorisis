"""Paths: what is inside a folder, and what is outside the ones we serve.

Filesystem work that has nothing to do with a web request — counting what is in a
folder, opening one in the desktop file manager, and above all deciding whether a
path the user supplied stays inside the directory we agreed to serve.

``resolve_subpath`` and ``authorize_vfs_path`` are security-critical. They are the
central guard between a user-supplied URL/path and the filesystem, and live here
rather than beside the request handlers so that the web routes, Socket.IO handlers,
FileWalker, CLI and annotator all enforce the exact same rules.
"""

from dataclasses import dataclass
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import unquote

import fs.path

import anagnorisis_core.storage.virtual_file_system as vfs


logger = logging.getLogger("file_paths")

# Matches credentials inside a URL authority: scheme://user:pass@host/...
_URL_CREDENTIALS_RE = re.compile(r'^([A-Za-z][A-Za-z0-9+.-]*://)([^/@]+)@')


def redact_url_credentials(url: str) -> str:
    """Replace embedded ``user:pass@`` in a VFS URL with ``***@`` for safe logging."""
    if not isinstance(url, str):
        return str(url)
    return _URL_CREDENTIALS_RE.sub(r'\1***@', url)


def get_folder_structure(folder_path, media_extensions=None):
    # Check if directory exists and return None if not
    if not os.path.isdir(folder_path):
        return None

    def count_files(folder):
        return sum(1 for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in media_extensions)

    def build_structure(path):
        folder_dict = {
            'name': os.path.basename(path),
            'num_files': count_files(path),
            'total_files': 0,
            'subfolders': {}
        }
        folder_dict['total_files'] = folder_dict['num_files']

        for subfolder in os.listdir(path):
            subfolder_path = os.path.join(path, subfolder)
            if os.path.isdir(subfolder_path):
                subfolder_structure = build_structure(subfolder_path)
                folder_dict['subfolders'][subfolder] = subfolder_structure
                folder_dict['total_files'] += subfolder_structure['total_files']

        return folder_dict
    return build_structure(folder_path)


def open_file_in_folder(file_path):
    if os.environ.get('RUNNING_IN_DOCKER', '').strip().lower() in ('1', 'true', 'yes'):
        logger.warning('open_file_in_folder is disabled inside Docker.')
        return

    file_path = os.path.normpath(file_path)
    logger.info(f'Opening file with path: "{file_path}"')

    if os.path.isfile(file_path):
        if sys.platform == "win32":  # Windows
            subprocess.run(["explorer", "/select,", file_path], check=True)
        elif sys.platform == "darwin":  # macOS
            subprocess.run(["open", "-R", file_path], check=True)
        else:  # Linux and other Unix-like OS
            abs_path = os.path.abspath(file_path)
            if os.environ.get('XDG_CURRENT_DESKTOP') in ['GNOME', 'Unity']:
                subprocess.run(['nautilus', '--no-desktop', abs_path])
            elif os.environ.get('XDG_CURRENT_DESKTOP') == 'KDE':
                subprocess.run(['dolphin', '--select', abs_path])
            else:
                logger.warning("Unsupported desktop environment. Please add support for your file manager.")
    else:
        logger.error("File does not exist.")


class PathTraversalError(Exception):
    pass


def resolve_subpath(base_dir: str, user_path: str | None) -> Path:
    """
    Safely resolve user_path inside base_dir. Raises PathTraversalError if escape attempt.
    Empty / None user_path returns base_dir.
    """
    if user_path is not None and ('\x00' in user_path):
        raise PathTraversalError("[FileManager] Null byte in path")

    base = Path(base_dir).resolve()
    if not user_path:
        return base

    # Reject absolute paths or backslashes attempting to escape base_dir
    if os.path.isabs(user_path):
        candidate = Path(user_path)
    else:
        candidate = base / user_path

    try:
        resolved = candidate.resolve()
        resolved.relative_to(base)  # raises ValueError if outside
    except Exception:
        raise PathTraversalError(f"[FileManager] Invalid path: {user_path}")
    return resolved


@dataclass(frozen=True)
class AuthorizedPath:
    """Canonicalized, authorized VFS path returned by :func:`authorize_vfs_path`."""
    base_url: str
    path_in_fs: str
    normalized_url: str
    matched_root: str
    is_local: bool

    @property
    def local_path(self) -> Optional[str]:
        """Real local POSIX path when ``is_local`` is True, else None."""
        return self.path_in_fs if self.is_local else None


def _has_dotdot_segment(raw_str: str) -> bool:
    """Return True if *raw_str* (or its URL-decoded form) contains a '..' path segment."""
    decoded = raw_str
    for _ in range(3):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt

    for variant in (raw_str, decoded):
        normalized = variant.replace('\\', '/')
        if '://' in normalized:
            _, normalized = normalized.split('://', 1)
        if any(seg == '..' for seg in normalized.split('/')):
            return True
    return False


def authorize_vfs_path(
    raw_url: str,
    allowed_roots: Iterable[str],
    *,
    allow_hidden: bool = False,
    allowed_suffixes: Optional[tuple[str, ...]] = None,
    require_local: bool = False,
) -> AuthorizedPath:
    """Validate and canonicalize *raw_url* against *allowed_roots* BEFORE any I/O.

    Enforces:
      1. Non-empty string, no null bytes (raw or URL-encoded), no ``..`` segments.
      2. Protocol + authority + POSIX path containment inside at least one
         canonical root in *allowed_roots* (prevents SSRF and prefix confusion
         such as ``/mnt/media_secret`` matching ``/mnt/media``).
      3. No hidden path segments (``/.git/``, ``/.ssh/``, ``/.env``, ``/.trash/``)
         inside the matched root unless ``allow_hidden=True``.
      4. For local ``osfs://`` paths, resolves symlinks via ``Path.resolve()`` and
         confirms the real target stays inside the real root directory.
      5. Optional case-insensitive filename suffix allowlist.

    Raises :class:`PathTraversalError` on any violation.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise PathTraversalError("Empty or invalid path.")

    if '\x00' in raw_url or '\x00' in unquote(raw_url):
        raise PathTraversalError("Null byte in path.")

    if _has_dotdot_segment(raw_url):
        raise PathTraversalError(f"Parent directory traversal not allowed: {raw_url}")

    try:
        base_url, path_in_fs = vfs.resolve_base_and_path_from_url(raw_url)
        clean_path = fs.path.abspath(fs.path.normpath(path_in_fs))
        normalized_url = vfs.join_fs_url(base_url, clean_path)
    except Exception as exc:
        raise PathTraversalError(f"Malformed VFS path: {raw_url}") from exc

    is_local = base_url.startswith('osfs://')
    if require_local and not is_local:
        raise PathTraversalError(f"Local filesystem path required: {raw_url}")

    # Match against canonicalized allowed roots (pick the longest matching root).
    best_match = None  # (len(root_clean), root_norm_url, root_clean, rel_path)
    for root in allowed_roots or ():
        if not isinstance(root, str) or not root.strip():
            continue
        try:
            root_base, root_path = vfs.resolve_base_and_path_from_url(root)
            root_clean = fs.path.abspath(fs.path.normpath(root_path))
        except Exception:
            continue

        if base_url != root_base:
            continue

        if root_clean == '/':
            rel_path = clean_path.lstrip('/')
        else:
            root_prefix = root_clean.rstrip('/')
            if clean_path == root_prefix:
                rel_path = ''
            elif clean_path.startswith(root_prefix + '/'):
                rel_path = clean_path[len(root_prefix) + 1:]
            else:
                continue

        root_norm_url = vfs.join_fs_url(root_base, root_clean)
        if best_match is None or len(root_clean) > best_match[0]:
            best_match = (len(root_clean), root_norm_url, root_clean, rel_path)

    if best_match is None:
        raise PathTraversalError(f"Path outside allowed roots: {redact_url_credentials(raw_url)}")

    _, matched_root_url, matched_root_path, rel_path = best_match

    # Reject hidden files OR files nested inside hidden directories (.git, .ssh, .env, .trash)
    if not allow_hidden and rel_path:
        for segment in rel_path.split('/'):
            if segment.startswith('.'):
                raise PathTraversalError(f"Hidden path segment not allowed: {raw_url}")

    # Defeat symlink escapes on local filesystems by checking realpath containment
    if is_local:
        try:
            real_root = Path(matched_root_path).resolve()
            real_target = Path(clean_path).resolve()
            real_target.relative_to(real_root)
        except Exception as exc:
            raise PathTraversalError(f"Resolved path escapes allowed root: {raw_url}") from exc

    # Optional extension/suffix allowlist (handles double suffixes like '.preview.jpg')
    if allowed_suffixes is not None:
        file_name = fs.path.basename(clean_path).lower()
        lowered = tuple(s.lower() for s in allowed_suffixes)
        if not file_name.endswith(lowered):
            raise PathTraversalError(f"File type not permitted: {file_name}")

    return AuthorizedPath(
        base_url=base_url,
        path_in_fs=clean_path,
        normalized_url=normalized_url,
        matched_root=matched_root_url,
        is_local=is_local,
    )
