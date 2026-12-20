"""
Security tests — HTTP + Socket.IO authentication, CORS, and path-traversal guards (Tier 3)

Tests the real `SecurityManager` and path-validation helpers directly from
`src.app_factory.security_manager` (no inlined copy that can drift from
production code).
"""
import base64
import pytest
from flask import Flask, jsonify, request
from flask_socketio import SocketIO

from src.app_factory.security_manager import (
    SecurityManager,
    has_parent_segment,
    is_dangerous_path,
    looks_like_path,
)


def _basic_auth_header(username: str, password: str) -> dict:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _build_secured_app(monkeypatch, *, username=None, password=None, cors_origins=None, secret_key=None):
    """Build a minimal Flask + SocketIO app wired identically to create_app()."""
    if username is None:
        monkeypatch.delenv("ANAGNORISIS_USERNAME", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_USERNAME", username)

    if password is None:
        monkeypatch.delenv("ANAGNORISIS_PASSWORD", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_PASSWORD", password)

    if cors_origins is None:
        monkeypatch.delenv("ANAGNORISIS_CORS_ALLOWED_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_CORS_ALLOWED_ORIGINS", cors_origins)

    if secret_key is None:
        monkeypatch.delenv("ANAGNORISIS_SECRET_KEY", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_SECRET_KEY", secret_key)

    app = Flask(__name__)
    app.config["TESTING"] = True
    app.config["SECRET_KEY"] = SecurityManager.resolve_secret_key(None)

    # Short ping intervals + monitor_clients=False keep Engine.IO's non-daemon
    # send_ping timer threads from delaying pytest process exit after tests pass.
    socketio = SocketIO(
        app,
        cors_allowed_origins=SecurityManager.get_cors_allowed_origins(),
        manage_session=False,
        monitor_clients=False,
        ping_interval=0.05,
        ping_timeout=0.05,
        path="/socket.io",
    )

    SecurityManager.init_app(app, socketio)

    @app.route("/search")
    def search():
        return jsonify({"query": request.args.get("q", "")})

    @app.route("/api/files", methods=["POST"])
    def files():
        return jsonify({"ok": True})

    return app, socketio


# ===========================================================================
# 1. Pure path-traversal helper tests
# ===========================================================================

class TestHelperFunctions:
    # -- looks_like_path --

    def test_looks_like_path_forward_slash(self):
        assert looks_like_path('/etc/passwd') is True

    def test_looks_like_path_backslash(self):
        assert looks_like_path('..\\secret') is True

    def test_looks_like_path_encoded_slash(self):
        assert looks_like_path('%2e%2e%2fsecret') is True

    def test_looks_like_path_plain_filename(self):
        assert looks_like_path('photo.jpg') is False

    # -- has_parent_segment --

    def test_has_parent_segment_simple(self):
        assert has_parent_segment('../secret') is True

    def test_has_parent_segment_multi_hop(self):
        assert has_parent_segment('../../etc/passwd') is True

    def test_has_parent_segment_url_encoded(self):
        assert has_parent_segment('%2e%2e/secret') is True

    def test_has_parent_segment_double_encoded(self):
        assert has_parent_segment('%252e%252e/secret') is True

    def test_has_parent_segment_triple_encoded(self):
        assert has_parent_segment('%25252e%25252e%25252fsecret') is True

    def test_has_parent_segment_ellipsis_filename_not_blocked(self):
        # '....flac' is a valid filename and should NOT be treated as traversal
        assert has_parent_segment('....flac') is False

    def test_has_parent_segment_normal_path(self):
        assert has_parent_segment('/images/photo.jpg') is False

    # -- is_dangerous_path (the combined check) --

    def test_dangerous_etc(self):
        assert is_dangerous_path('/etc/passwd') is True
        assert is_dangerous_path('/etc/shadow') is True
        assert is_dangerous_path('/etc') is True

    def test_dangerous_proc_sys_root(self):
        assert is_dangerous_path('/proc/self/environ') is True
        assert is_dangerous_path('/sys/class/net') is True
        assert is_dangerous_path('/root/.ssh/id_rsa') is True

    def test_dangerous_null_byte(self):
        assert is_dangerous_path('photo.jpg\x00.png') is True
        assert is_dangerous_path('photo.jpg%00.png') is True

    def test_dangerous_traversal(self):
        assert is_dangerous_path('../../../etc/passwd') is True
        assert is_dangerous_path('..') is True

    def test_dangerous_encoded_traversal(self):
        assert is_dangerous_path('%2e%2e/%2e%2e/secret') is True
        assert is_dangerous_path('%2e%2e%2fsecret') is True

    def test_dangerous_double_encoded_traversal(self):
        assert is_dangerous_path('%252e%252e/secret') is True
        assert is_dangerous_path('%252e%252e%252fsecret') is True

    def test_safe_normal_query(self):
        assert is_dangerous_path('cats') is False

    def test_safe_image_path(self):
        assert is_dangerous_path('/images/holiday/photo.jpg') is False
        assert is_dangerous_path('osfs:///mnt/media/images/holiday/photo.jpg') is False

    def test_safe_dotdot_in_filename(self):
        # '....flac' contains dots but no path separator — not dangerous
        assert is_dangerous_path('....flac') is False

    def test_dangerous_backslash_traversal(self):
        assert is_dangerous_path('..\\..\\windows\\system32') is True

    def test_dangerous_mixed_case(self):
        # /ETC/ should match because we lowercase before checking
        assert is_dangerous_path('/ETC/passwd') is True


# ===========================================================================
# 2. HTTP path-traversal middleware tests (real SecurityManager)
# ===========================================================================

class TestFlaskBlockPathTraversal:
    @pytest.fixture
    def client(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch)
        with app.test_client() as c:
            yield c

    # -- Query-parameter attacks --

    def test_traversal_in_query_param_blocked(self, client):
        r = client.get('/search?q=../../../etc/passwd')
        assert r.status_code == 403

    def test_etc_path_in_query_param_blocked(self, client):
        r = client.get('/search?q=/etc/shadow')
        assert r.status_code == 403

    def test_proc_path_in_query_param_blocked(self, client):
        r = client.get('/search?q=/proc/self/environ')
        assert r.status_code == 403

    def test_url_encoded_traversal_in_query_blocked(self, client):
        r = client.get('/search?q=%2e%2e%2f%2e%2e%2fetc%2fpasswd')
        assert r.status_code == 403

    def test_double_encoded_traversal_blocked(self, client):
        r = client.get('/search?q=%252e%252e%2fsecret')
        assert r.status_code == 403

    def test_double_encoded_slash_traversal_blocked(self, client):
        r = client.get('/search?q=%252e%252e%252fsecret')
        assert r.status_code == 403

    def test_backslash_traversal_blocked(self, client):
        r = client.get('/search?q=..\\..\\windows\\system32')
        assert r.status_code == 403

    def test_safe_query_allowed(self, client):
        r = client.get('/search?q=cats')
        assert r.status_code == 200

    def test_safe_image_path_allowed(self, client):
        r = client.get('/search?q=images/holiday/photo.jpg')
        assert r.status_code == 200

    # -- JSON body attacks --

    def test_traversal_in_json_body_blocked(self, client):
        r = client.post(
            '/api/files',
            json={'path': '../../../etc/passwd'},
            content_type='application/json',
        )
        assert r.status_code == 403

    def test_encoded_slash_traversal_in_json_body_blocked(self, client):
        r = client.post(
            '/api/files',
            json={'path': '%2e%2e%2fapp%2fconfig.yaml'},
            content_type='application/json',
        )
        assert r.status_code == 403

    def test_nested_traversal_in_json_blocked(self, client):
        r = client.post(
            '/api/files',
            json={'data': {'file': '../../secret.txt'}},
            content_type='application/json',
        )
        assert r.status_code == 403

    def test_list_traversal_in_json_blocked(self, client):
        r = client.post(
            '/api/files',
            json={'files': ['normal.jpg', '../../../etc/passwd']},
            content_type='application/json',
        )
        assert r.status_code == 403

    def test_safe_json_body_allowed(self, client):
        r = client.post(
            '/api/files',
            json={'folder': 'images/vacation'},
            content_type='application/json',
        )
        assert r.status_code == 200

    # -- Form data attacks --

    def test_traversal_in_form_blocked(self, client):
        r = client.post('/api/files', data={'path': '../../../etc/passwd'})
        assert r.status_code == 403

    def test_safe_form_allowed(self, client):
        r = client.post('/api/files', data={'folder': 'images'})
        assert r.status_code == 200

    # -- Dotdot filename edge case --

    def test_dotdot_filename_not_blocked(self, client):
        r = client.get('/search?q=....flac')
        assert r.status_code == 200

    def test_mixed_case_etc_blocked(self, client):
        r = client.get('/search?q=/ETC/passwd')
        assert r.status_code == 403


# ===========================================================================
# 3. Socket.IO + HTTP Authentication tests
# ===========================================================================

class TestSocketIOAuthentication:
    def test_http_and_socketio_polling_blocked_without_credentials(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        with app.test_client() as client:
            r_http = client.get('/search?q=cats')
            assert r_http.status_code == 401
            assert 'Basic' in r_http.headers.get('WWW-Authenticate', '')

            r_sio = client.get('/socket.io/?EIO=4&transport=polling')
            assert r_sio.status_code == 401
            assert 'Basic' in r_sio.headers.get('WWW-Authenticate', '')

    def test_socketio_polling_blocked_with_wrong_credentials(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        with app.test_client() as client:
            r = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers=_basic_auth_header("alice", "wrong"),
            )
            assert r.status_code == 401

    def test_socketio_polling_allowed_with_basic_auth(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        with app.test_client() as client:
            r = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers=_basic_auth_header("alice", "s3cret-password"),
            )
            assert r.status_code == 200

    def test_socketio_polling_allowed_with_signed_session_cookie_after_http_login(self, monkeypatch):
        """Simulates browsers (e.g. Safari/Firefox) that omit Authorization on
        WebSocket upgrades and send only the same-origin session cookie."""
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        with app.test_client() as client:
            # 1. Authenticate over HTTP (stamps signed HttpOnly session cookie)
            r_login = client.get(
                '/search?q=cats',
                headers=_basic_auth_header("alice", "s3cret-password"),
            )
            assert r_login.status_code == 200
            set_cookie = r_login.headers.get('Set-Cookie', '')
            assert 'HttpOnly' in set_cookie
            assert 'SameSite=Lax' in set_cookie

            # 2. Follow-up /socket.io request WITHOUT Authorization header succeeds via cookie
            r_sio = client.get('/socket.io/?EIO=4&transport=polling')
            assert r_sio.status_code == 200

            # 3. Explicit BAD Authorization header must NOT fall back to session cookie
            r_bad = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers=_basic_auth_header("alice", "wrong"),
            )
            assert r_bad.status_code == 401

    def test_socketio_rejects_cookie_forged_with_wrong_secret(self, monkeypatch):
        """A session cookie signed with a different secret key must be rejected."""
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")

        # Forge a Flask session cookie signed with an attacker-chosen key
        forger = Flask(__name__)
        forger.config['SECRET_KEY'] = 'attacker-guessed-key'
        serializer = forger.session_interface.get_signing_serializer(forger)
        forged_cookie = serializer.dumps({'_anag_auth_user': 'alice', '_anag_auth_token': 'fake'})

        with app.test_client() as client:
            r = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Cookie': f'session={forged_cookie}'},
            )
            assert r.status_code == 401

    def test_socketio_http_polling_post_body_preserved_through_wsgi_middleware(self, monkeypatch):
        """Verify our outer WSGI middleware does not consume wsgi.input during
        Engine.IO HTTP long-polling POST requests."""
        import json as _json
        app, _ = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        auth_hdr = _basic_auth_header("alice", "s3cret-password")

        with app.test_client() as client:
            # 1. Open Engine.IO polling session (returns payload like '0{"sid":"..."}')
            r_open = client.get('/socket.io/?EIO=4&transport=polling', headers=auth_hdr)
            assert r_open.status_code == 200
            body = r_open.get_data(as_text=True)
            assert body.startswith('0{')
            sid = _json.loads(body[1:])['sid']

            # 2. Send Socket.IO namespace connect packet ('40') via POST polling
            r_post = client.post(
                f'/socket.io/?EIO=4&transport=polling&sid={sid}',
                data='40',
                content_type='text/plain',
                headers=auth_hdr,
            )
            assert r_post.status_code == 200
            assert r_post.get_data(as_text=True).lower() == 'ok'

    def test_socketio_connect_refused_before_downstream_connect_handler_runs(self, monkeypatch):
        """Even when WatchdogManager registers @socketio.on('connect') AFTER
        SecurityManager.init_app(), unauthenticated clients must be refused and
        must never receive logs or module statuses."""
        app, socketio = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")
        connect_called = []

        @socketio.on('connect')
        def downstream_connect():
            connect_called.append(True)
            socketio.emit('log_history', {'data': 'secret logs'}, room=request.sid)

        # Unauthenticated client is rejected; downstream_connect never runs
        unauth_client = socketio.test_client(app)
        assert unauth_client.is_connected() is False
        assert connect_called == []

        # Authenticated client succeeds and downstream_connect runs
        auth_client = socketio.test_client(
            app, headers=_basic_auth_header("alice", "s3cret-password")
        )
        assert auth_client.is_connected() is True
        assert connect_called == [True]
        received = auth_client.get_received()
        assert any(pkt['name'] == 'log_history' for pkt in received)
        auth_client.disconnect()

    def test_socketio_events_both_decorator_and_on_event_work_when_authenticated(self, monkeypatch):
        app, socketio = _build_secured_app(monkeypatch, username="alice", password="s3cret-password")

        @socketio.on('decorator_event')
        def handle_dec(data):
            return {'via': 'decorator', 'path': data.get('path')}

        def handle_on_event(data):
            return {'via': 'on_event', 'path': data.get('path')}

        socketio.on_event('method_event', handle_on_event)

        client = socketio.test_client(
            app, headers=_basic_auth_header("alice", "s3cret-password")
        )
        assert client.is_connected() is True
        assert client.emit('decorator_event', {'path': 'osfs:///mnt/media/a.jpg'}, callback=True) == {
            'via': 'decorator', 'path': 'osfs:///mnt/media/a.jpg',
        }
        assert client.emit('method_event', {'path': 'osfs:///mnt/media/b.jpg'}, callback=True) == {
            'via': 'on_event', 'path': 'osfs:///mnt/media/b.jpg',
        }
        client.disconnect()

    def test_auth_inactive_when_env_unset(self, monkeypatch):
        app, socketio = _build_secured_app(monkeypatch)
        with app.test_client() as client:
            assert client.get('/search?q=cats').status_code == 200
            assert client.get('/socket.io/?EIO=4&transport=polling').status_code == 200

        sio_client = socketio.test_client(app)
        assert sio_client.is_connected() is True
        sio_client.disconnect()


# ===========================================================================
# 4. Socket.IO Path-Traversal Guard tests
# ===========================================================================

class TestSocketIOPathTraversal:
    def test_wsgi_blocks_traversal_in_socketio_query_string(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch)
        with app.test_client() as client:
            r = client.get('/socket.io/?EIO=4&transport=polling&path=../../etc/passwd')
            assert r.status_code == 403

    @pytest.mark.parametrize("bad_path", [
        "../../../etc/passwd",
        "osfs:///mnt/media/../../app/app.py",
        "%2e%2e%2fapp%2fconfig.yaml",
        "%252e%252e%252fsecret.txt",
        "/etc/shadow",
        "/proc/self/environ",
        "/sys/kernel/notes",
        "/root/.ssh/id_rsa",
        "osfs:///mnt/media/photo.jpg\x00.png",
        "..\\..\\windows\\system32",
    ])
    def test_socketio_event_blocks_traversal_in_string_and_dict_payloads(self, monkeypatch, bad_path):
        app, socketio = _build_secured_app(monkeypatch)
        invoked = []

        @socketio.on('emit_text_page_get_file_content')
        def handle_open(data):
            invoked.append(data)
            return {'ok': True}

        socketio.on_event('emit_images_page_send_file_to_trash', lambda p: invoked.append(p) or {'ok': True})

        sio_client = socketio.test_client(app)
        res_dict = sio_client.emit('emit_text_page_get_file_content', {'file_path': bad_path}, callback=True)
        res_str = sio_client.emit('emit_images_page_send_file_to_trash', bad_path, callback=True)
        sio_client.disconnect()

        assert res_dict == {'error': 'Forbidden: invalid path'}
        assert res_str == {'error': 'Forbidden: invalid path'}
        assert invoked == [], "Handler must never run when path traversal is detected"

    def test_socketio_event_blocks_traversal_in_nested_list(self, monkeypatch):
        app, socketio = _build_secured_app(monkeypatch)
        invoked = []
        socketio.on_event('emit_images_page_move_files', lambda d: invoked.append(d) or {'ok': True})

        sio_client = socketio.test_client(app)
        res = sio_client.emit(
            'emit_images_page_move_files',
            {
                'files': ['osfs:///mnt/media/images/ok.jpg', 'osfs:///mnt/media/../../app/app.py'],
                'target_folder': 'osfs:///mnt/media/images/sorted',
            },
            callback=True,
        )
        sio_client.disconnect()

        assert res == {'error': 'Forbidden: invalid path'}
        assert invoked == []

    def test_socketio_allows_document_content_mentioning_etc_while_checking_file_path(self, monkeypatch):
        """A user's markdown note in text_content may legitimately mention /etc/hosts
        or ../image.png, while file_path in the same payload must still be guarded."""
        app, socketio = _build_secured_app(monkeypatch)
        saved = []

        def handle_save(data):
            saved.append(data)
            return {'saved': True}

        socketio.on_event('emit_text_page_save_file_content', handle_save)

        sio_client = socketio.test_client(app)

        # Safe file_path + note body mentioning /etc/nginx and ../diagram.png -> ALLOWED
        ok_res = sio_client.emit(
            'emit_text_page_save_file_content',
            {
                'file_path': 'osfs:///mnt/media/text/linux_notes.md',
                'text_content': 'Edit /etc/nginx/nginx.conf and see ![pic](../diagram.png)',
            },
            callback=True,
        )
        assert ok_res == {'saved': True}
        assert len(saved) == 1

        # Dangerous file_path + safe text_content -> BLOCKED
        bad_res = sio_client.emit(
            'emit_text_page_save_file_content',
            {
                'file_path': 'osfs:///mnt/media/text/../../app/app.py',
                'text_content': 'print("pwned")',
            },
            callback=True,
        )
        assert bad_res == {'error': 'Forbidden: invalid path'}
        assert len(saved) == 1

        sio_client.disconnect()

    def test_socketio_allows_legitimate_ellipsis_filename(self, monkeypatch):
        app, socketio = _build_secured_app(monkeypatch)
        socketio.on_event('emit_music_page_get_song_details', lambda d: {'ok': d['file_path']})

        sio_client = socketio.test_client(app)
        res = sio_client.emit(
            'emit_music_page_get_song_details',
            {'file_path': 'osfs:///mnt/media/music/....flac'},
            callback=True,
        )
        sio_client.disconnect()
        assert res == {'ok': 'osfs:///mnt/media/music/....flac'}


# ===========================================================================
# 5. Socket.IO CORS Origin & SECRET_KEY tests
# ===========================================================================

class TestSocketIOCORSAndSecretKey:
    def test_cross_origin_socketio_rejected_by_default(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch)
        with app.test_client() as client:
            r_evil = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Origin': 'https://evil.example'},
            )
            assert r_evil.status_code == 400

    def test_same_origin_socketio_allowed_by_default(self, monkeypatch):
        app, _ = _build_secured_app(monkeypatch)
        with app.test_client() as client:
            r_same = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Host': '192.168.1.50:5001', 'Origin': 'http://192.168.1.50:5001'},
            )
            assert r_same.status_code == 200

    def test_explicit_cors_allowlist_env_var(self, monkeypatch):
        app, _ = _build_secured_app(
            monkeypatch,
            cors_origins='https://anagnorisis.lan, http://192.168.1.50:5001',
        )
        with app.test_client() as client:
            r_ok = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Origin': 'https://anagnorisis.lan'},
            )
            assert r_ok.status_code == 200

            r_bad = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Origin': 'https://evil.example'},
            )
            assert r_bad.status_code == 400

    def test_missing_or_empty_secret_key_generates_random_key(self, monkeypatch):
        monkeypatch.delenv('ANAGNORISIS_SECRET_KEY', raising=False)
        k1 = SecurityManager.resolve_secret_key(None)
        k2 = SecurityManager.resolve_secret_key('')
        assert len(k1) >= 64
        assert len(k2) >= 64
        assert k1 != k2  # freshly generated each call

    def test_explicit_config_secret_key_is_used(self, monkeypatch):
        monkeypatch.delenv('ANAGNORISIS_SECRET_KEY', raising=False)
        assert SecurityManager.resolve_secret_key('explicit-config-key') == 'explicit-config-key'

    def test_env_secret_key_takes_precedence(self, monkeypatch):
        monkeypatch.setenv('ANAGNORISIS_SECRET_KEY', 'my-strong-env-secret-key')
        assert SecurityManager.resolve_secret_key('explicit-config-key') == 'my-strong-env-secret-key'


# ===========================================================================
# 6. HTTP Security Headers, /files/, /modules/, and Module Containment tests
# ===========================================================================

class TestRouteAndFileHardening:
    def _build_app_with_routes(self, monkeypatch, tmp_path):
        """Build a lightweight Flask app with real SecurityManager + RouteManager."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.app_factory.route_manager import RouteManager

        monkeypatch.delenv("ANAGNORISIS_USERNAME", raising=False)
        monkeypatch.delenv("ANAGNORISIS_PASSWORD", raising=False)

        media_dir = tmp_path / "media"
        config_dir = tmp_path / "project_config"
        yt_dir = config_dir / "modules" / "YouTube"
        media_dir.mkdir(parents=True)
        yt_dir.mkdir(parents=True)

        app = Flask(__name__)
        app.config["TESTING"] = True
        app.config["SECRET_KEY"] = SecurityManager.resolve_secret_key(None)
        app.root_folder = str(tmp_path)
        app.cfg = SimpleNamespace(
            main={"project_config_directory": str(config_dir)},
        )
        app.user_cfg = SimpleNamespace(
            servers=[{"name": "Local", "url": f"osfs://{media_dir}/"}],
        )

        # Create minimal modules/ folder with a .js asset and a .py source file
        mod_dir = tmp_path / "modules" / "text"
        mod_dir.mkdir(parents=True)
        (mod_dir / "main.js").write_text("console.log('ok');")
        (mod_dir / "serve.py").write_text("SECRET_CODE = 1")

        SecurityManager.init_app(app)
        with patch("src.app_factory.route_manager.ExtensionManager.get_extension_names", return_value=[]):
            RouteManager.init_app(app)

        return app, media_dir, config_dir, yt_dir

    def test_security_headers_attached_to_responses(self, monkeypatch, tmp_path):
        app, media_dir, _, _ = self._build_app_with_routes(monkeypatch, tmp_path)
        (media_dir / "hello.txt").write_text("hi")

        with app.test_client() as client:
            r = client.get(f"/files/osfs://{media_dir}/hello.txt")
            assert r.status_code == 200
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("X-Frame-Options") == "DENY"
            assert r.headers.get("Referrer-Policy") == "same-origin"

    def test_files_route_authorizes_before_opening_fs(self, monkeypatch, tmp_path):
        """Unauthorized VFS URLs (including remote protocols) must be rejected
        with 403 BEFORE fs.open_fs() is ever called (no pre-auth SSRF)."""
        from unittest.mock import patch

        app, _, _, _ = self._build_app_with_routes(monkeypatch, tmp_path)
        with patch("src.app_factory.route_manager.fs.open_fs") as mock_open:
            with app.test_client() as client:
                r_remote = client.get("/files/webdav://192.168.1.99:6001/secret.txt")
                r_local = client.get("/files/osfs:///app/config.yaml")

            assert r_remote.status_code == 403
            assert r_local.status_code == 403
            mock_open.assert_not_called()

    def test_files_route_blocks_symlinks_hidden_dirs_and_cookies(self, monkeypatch, tmp_path):
        app, media_dir, _, yt_dir = self._build_app_with_routes(monkeypatch, tmp_path)

        # Hidden directory inside media (.git/config)
        (media_dir / ".git").mkdir()
        (media_dir / ".git" / "config").write_text("[core]")

        # Symlink escaping media
        outside = tmp_path / "outside.txt"
        outside.write_text("leaked")
        symlink = media_dir / "escape.txt"
        symlink.symlink_to(outside)

        # YouTube cookies.txt vs allowed .preview.jpg sidecar
        (yt_dir / "cookies.txt").write_text("# Netscape HTTP Cookie File")
        (yt_dir / "dQw4w9WgXcQ.link.preview.jpg").write_bytes(b"\xff\xd8\xff\xe0")

        with app.test_client() as client:
            assert client.get(f"/files/osfs://{media_dir}/.git/config").status_code == 403
            assert client.get(f"/files/osfs://{symlink}").status_code == 403
            assert client.get(f"/files/osfs://{yt_dir}/cookies.txt").status_code == 403
            assert client.get(f"/files/osfs://{yt_dir}/dQw4w9WgXcQ.link.preview.jpg").status_code == 200

    def test_files_route_forces_attachment_and_sandbox_csp_for_html_and_svg(self, monkeypatch, tmp_path):
        app, media_dir, _, _ = self._build_app_with_routes(monkeypatch, tmp_path)
        (media_dir / "evil.html").write_text("<script>alert(1)</script>")
        (media_dir / "icon.svg").write_text("<svg onload='alert(1)'/>")
        (media_dir / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0")

        with app.test_client() as client:
            r_html = client.get(f"/files/osfs://{media_dir}/evil.html")
            assert r_html.status_code == 200
            assert "attachment" in r_html.headers.get("Content-Disposition", "").lower()
            assert r_html.headers.get("Content-Security-Policy") == "sandbox"

            r_svg = client.get(f"/files/osfs://{media_dir}/icon.svg")
            assert r_svg.status_code == 200
            assert "attachment" in r_svg.headers.get("Content-Disposition", "").lower()
            assert r_svg.headers.get("Content-Security-Policy") == "sandbox"

            # Regular image remains inline (no forced download)
            r_jpg = client.get(f"/files/osfs://{media_dir}/photo.jpg")
            assert r_jpg.status_code == 200
            assert "attachment" not in r_jpg.headers.get("Content-Disposition", "").lower()

    def test_modules_static_route_blocks_python_source_and_allows_js(self, monkeypatch, tmp_path):
        app, _, _, _ = self._build_app_with_routes(monkeypatch, tmp_path)

        with app.test_client() as client:
            assert client.get("/modules/text/main.js").status_code == 200
            assert client.get("/modules/text/serve.py").status_code == 403

    def test_websearch_url_to_filepath_strips_traversal(self, tmp_path):
        pytest.importorskip("markitdown")
        from modules.WebSearch.crawler import _url_to_filepath

        out = _url_to_filepath("https://example.com/../../etc/passwd", str(tmp_path))
        assert out.startswith(str(tmp_path.resolve()))
        assert ".." not in out


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
