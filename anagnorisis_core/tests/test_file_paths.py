"""
Tests for anagnorisis_core/file_paths.py — resolve_subpath() and get_folder_structure()

resolve_subpath() is security-critical: it must prevent path traversal
attacks by raising PathTraversalError for any path that escapes base_dir.

Covers:
  - Valid sub-paths are returned as resolved Path objects inside base_dir
  - None / empty user_path returns base_dir itself
  - Simple '../' traversal raises PathTraversalError
  - Multi-hop traversal ('../../') raises PathTraversalError
  - URL-decoded traversal ('%2e%2e/') raises PathTraversalError
  - Double-encoded traversal ('%252e%252e/') raises PathTraversalError
  - Absolute path that escapes base_dir raises PathTraversalError
  - Symlink pointing outside base_dir raises PathTraversalError
  - get_folder_structure() returns None for non-existent directories
  - get_folder_structure() counts files correctly for known extensions
"""
import os
import pytest
from pathlib import Path
from urllib.parse import unquote

from anagnorisis_core.storage.file_paths import (
    AuthorizedPath,
    PathTraversalError,
    authorize_vfs_path,
    get_folder_structure,
    redact_url_credentials,
    resolve_subpath,
)


# ===========================================================================
# resolve_subpath
# ===========================================================================

class TestResolveSubpath:
    def test_valid_subpath_returns_path(self, tmp_path):
        sub = tmp_path / 'images' / 'photo.jpg'
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.touch()
        result = resolve_subpath(str(tmp_path), 'images/photo.jpg')
        assert result == sub.resolve()

    def test_none_user_path_returns_base(self, tmp_path):
        result = resolve_subpath(str(tmp_path), None)
        assert result == tmp_path.resolve()

    def test_empty_string_returns_base(self, tmp_path):
        result = resolve_subpath(str(tmp_path), '')
        assert result == tmp_path.resolve()

    def test_simple_traversal_blocked(self, tmp_path):
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), '../secret')

    def test_multi_hop_traversal_blocked(self, tmp_path):
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), '../../etc/passwd')

    def test_url_decoded_traversal_blocked(self, tmp_path):
        # %2e%2e decodes to '..'  — resolve_subpath receives the decoded form
        decoded = unquote('%2e%2e/secret')  # '../secret'
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), decoded)

    def test_double_url_encoded_traversal_blocked(self, tmp_path):
        # %252e%252e → (first unquote) → %2e%2e → (second unquote) → '..'
        double_encoded = unquote(unquote('%252e%252e/secret'))
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), double_encoded)

    def test_absolute_path_escaping_base_blocked(self, tmp_path):
        # Passing an absolute path outside base_dir should be blocked
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), '/etc/passwd')

    def test_symlink_outside_base_blocked(self, tmp_path):
        # Create a symlink inside base that points outside
        outside = tmp_path.parent / 'outside_target'
        outside.mkdir(exist_ok=True)
        link = tmp_path / 'evil_link'
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported on this platform")
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), 'evil_link')

    def test_deeply_nested_valid_path(self, tmp_path):
        deep = tmp_path / 'a' / 'b' / 'c' / 'file.txt'
        deep.parent.mkdir(parents=True)
        deep.touch()
        result = resolve_subpath(str(tmp_path), 'a/b/c/file.txt')
        assert result == deep.resolve()

    def test_path_with_dot_components_inside_base(self, tmp_path):
        # 'images/./photo.jpg' is still inside base
        sub = tmp_path / 'images' / 'photo.jpg'
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.touch()
        result = resolve_subpath(str(tmp_path), 'images/./photo.jpg')
        assert result == sub.resolve()

    def test_traversal_to_sibling_directory_blocked(self, tmp_path):
        # Go up one level then into a *different* sibling directory — this
        # escapes base_dir and must be blocked.
        # Note: '../<same_dir_name>/file' is NOT tested here because resolving
        # it yields a path inside tmp_path (the OS collapses the round-trip),
        # so resolve_subpath correctly allows it.
        sibling = tmp_path.parent / 'sibling_dir'
        sibling.mkdir(exist_ok=True)
        with pytest.raises(PathTraversalError):
            resolve_subpath(str(tmp_path), f'../sibling_dir/secret.txt')


# ===========================================================================
# get_folder_structure
# ===========================================================================

class TestGetFolderStructure:
    def test_nonexistent_directory_returns_none(self, tmp_path):
        result = get_folder_structure(str(tmp_path / 'does_not_exist'), media_extensions=['.jpg'])
        assert result is None

    def test_empty_directory_zero_files(self, tmp_path):
        result = get_folder_structure(str(tmp_path), media_extensions=['.jpg'])
        assert result is not None
        assert result['num_files'] == 0
        assert result['total_files'] == 0

    def test_counts_files_with_matching_extension(self, tmp_path):
        (tmp_path / 'a.jpg').touch()
        (tmp_path / 'b.jpg').touch()
        (tmp_path / 'c.txt').touch()  # should not be counted
        result = get_folder_structure(str(tmp_path), media_extensions=['.jpg'])
        assert result['num_files'] == 2

    def test_ignores_non_matching_extensions(self, tmp_path):
        (tmp_path / 'track.mp3').touch()
        result = get_folder_structure(str(tmp_path), media_extensions=['.jpg'])
        assert result['num_files'] == 0

    def test_counts_subdirectory_files_in_total(self, tmp_path):
        sub = tmp_path / 'sub'
        sub.mkdir()
        (tmp_path / 'root.jpg').touch()
        (sub / 'nested.jpg').touch()
        result = get_folder_structure(str(tmp_path), media_extensions=['.jpg'])
        assert result['total_files'] == 2
        assert result['num_files'] == 1

    def test_structure_contains_subfolder_key(self, tmp_path):
        sub = tmp_path / 'animals'
        sub.mkdir()
        (sub / 'cat.jpg').touch()
        result = get_folder_structure(str(tmp_path), media_extensions=['.jpg'])
        assert 'animals' in result['subfolders']
        assert result['subfolders']['animals']['num_files'] == 1


# ===========================================================================
# authorize_vfs_path & redact_url_credentials
# ===========================================================================

class TestAuthorizeVfsPath:
    def test_valid_local_file_allowed(self, tmp_path):
        media = tmp_path / 'media'
        pic = media / 'images' / 'cat.jpg'
        pic.parent.mkdir(parents=True)
        pic.write_bytes(b'jpeg')

        res = authorize_vfs_path(f'osfs://{pic}', [f'osfs://{media}/'])
        assert isinstance(res, AuthorizedPath)
        assert res.is_local is True
        assert res.local_path == str(pic)

    def test_valid_remote_file_allowed(self):
        roots = ['osfs:///mnt/media/', 'webdav://192.168.1.10:6001/']
        res = authorize_vfs_path('webdav://192.168.1.10:6001/music/song.mp3', roots)
        assert res.is_local is False
        assert res.base_url == 'webdav://192.168.1.10:6001/'
        assert res.path_in_fs == '/music/song.mp3'

    def test_unconfigured_remote_protocol_rejected(self):
        roots = ['osfs:///mnt/media/']
        for bad in (
            'ftp://evil.example/file.txt',
            'smb://192.168.1.1/share/secret.txt',
            'webdav://192.168.1.10:6001/file.txt',
            'ssh://192.168.1.1/etc/passwd',
        ):
            with pytest.raises(PathTraversalError):
                authorize_vfs_path(bad, roots)

    def test_directory_prefix_confusion_blocked(self, tmp_path):
        media = tmp_path / 'media'
        secret = tmp_path / 'media_secret'
        media.mkdir()
        secret.mkdir()
        target = secret / 'private.txt'
        target.write_text('top secret')

        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{target}', [f'osfs://{media}/'])

    def test_dotdot_traversal_blocked(self, tmp_path):
        media = tmp_path / 'media'
        media.mkdir()
        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{media}/../../etc/passwd', [f'osfs://{media}/'])
        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{media}/%2e%2e/secret.txt', [f'osfs://{media}/'])

    def test_hidden_file_and_hidden_directory_blocked(self, tmp_path):
        media = tmp_path / 'media'
        (media / '.git').mkdir(parents=True)
        (media / '.git' / 'config').write_text('[core]')
        (media / '.env').write_text('SECRET=1')

        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{media}/.git/config', [f'osfs://{media}/'])
        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{media}/.env', [f'osfs://{media}/'])

    def test_symlink_escaping_root_blocked(self, tmp_path):
        media = tmp_path / 'media'
        outside = tmp_path / 'outside'
        media.mkdir()
        outside.mkdir()
        secret = outside / 'secret.txt'
        secret.write_text('secret')

        link = media / 'leak.txt'
        try:
            link.symlink_to(secret)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported on this platform")

        with pytest.raises(PathTraversalError):
            authorize_vfs_path(f'osfs://{link}', [f'osfs://{media}/'])

    def test_symlink_inside_same_root_allowed(self, tmp_path):
        media = tmp_path / 'media'
        media.mkdir()
        real_file = media / 'real.jpg'
        real_file.write_bytes(b'ok')
        link = media / 'alias.jpg'
        try:
            link.symlink_to(real_file)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported on this platform")

        res = authorize_vfs_path(f'osfs://{link}', [f'osfs://{media}/'])
        assert res.is_local is True

    def test_require_local_rejects_remote_url(self):
        roots = ['webdav://192.168.1.10:6001/']
        with pytest.raises(PathTraversalError):
            authorize_vfs_path('webdav://192.168.1.10:6001/note.txt', roots, require_local=True)

    def test_allowed_suffixes_blocks_cookies_allows_sidecars(self, tmp_path):
        mod_dir = tmp_path / 'modules' / 'YouTube'
        mod_dir.mkdir(parents=True)
        (mod_dir / 'cookies.txt').write_text('# Netscape')
        (mod_dir / 'abc12345678.link.preview.jpg').write_bytes(b'jpg')

        suffixes = ('.link', '.preview.jpg', '.meta')
        with pytest.raises(PathTraversalError):
            authorize_vfs_path(
                f'osfs://{mod_dir}/cookies.txt',
                [f'osfs://{tmp_path}/modules/'],
                allowed_suffixes=suffixes,
            )

        res = authorize_vfs_path(
            f'osfs://{mod_dir}/abc12345678.link.preview.jpg',
            [f'osfs://{tmp_path}/modules/'],
            allowed_suffixes=suffixes,
        )
        assert res.local_path.endswith('.preview.jpg')

    def test_redact_url_credentials(self):
        assert redact_url_credentials('webdav://alice:s3cret@192.168.1.5:6001/media') == 'webdav://***@192.168.1.5:6001/media'
        assert redact_url_credentials('osfs:///mnt/media/cat.jpg') == 'osfs:///mnt/media/cat.jpg'

    def test_file_walker_blocks_dotdot_and_escaping_symlinks(self, tmp_path):
        from types import SimpleNamespace
        from anagnorisis_core.storage.file_walker import FileWalker

        media = tmp_path / 'media'
        outside = tmp_path / 'outside'
        cache_dir = tmp_path / 'cache'
        media.mkdir()
        outside.mkdir()
        (media / 'safe.jpg').write_bytes(b'ok')
        secret = outside / 'secret.jpg'
        secret.write_bytes(b'secret')
        link = media / 'escaped.jpg'
        try:
            link.symlink_to(secret)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported on this platform")

        walker = FileWalker([SimpleNamespace(name='Local', url=f'osfs://{media}/')], str(cache_dir))

        # Traversal with '..' inside allowed prefix must return empty
        assert walker.walk(f'osfs://{media}/../outside', {'.jpg'}) == []

        # Normal walk returns only safe.jpg and skips the escaping symlink
        found = walker.walk(f'osfs://{media}/', {'.jpg'})
        assert len(found) == 1
        assert found[0].endswith('/safe.jpg')


if __name__ == '__main__':
    import pytest
    pytest.main([__file__, '-v'])
