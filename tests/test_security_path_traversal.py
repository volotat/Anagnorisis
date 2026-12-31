"""
Security tests — Multi-user HTTP + Socket.IO authentication, CORS, and path-traversal guards (Tier 3)

Tests the real `SecurityManager` and path-validation helpers directly from
`src.app_factory.security_manager` (no inlined copy that can drift from
production code).
"""
import os
import tempfile
from types import SimpleNamespace

import pytest
from flask import Flask, jsonify, request
from flask_socketio import SocketIO

from src.app_factory.auth_routes import register_auth_routes
from src.app_factory.security_manager import (
    SESSION_TOKEN_KEY,
    SecurityManager,
    has_parent_segment,
    is_dangerous_path,
    looks_like_path,
)
from src.db_models import db
from src.user_manager import create_initial_admin, create_session, revoke_all_user_sessions


def _build_secured_app(
    monkeypatch,
    *,
    tmp_path=None,
    create_admin=True,
    admin_username="alice",
    admin_password="s3cret-password",
    cors_origins=None,
    secret_key=None,
    csrf_enabled=False,
):
    """Build a minimal Flask + SocketIO + SQLite app wired identically to create_app()."""
    if cors_origins is None:
        monkeypatch.delenv("ANAGNORISIS_CORS_ALLOWED_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_CORS_ALLOWED_ORIGINS", cors_origins)

    if secret_key is None:
        monkeypatch.delenv("ANAGNORISIS_SECRET_KEY", raising=False)
    else:
        monkeypatch.setenv("ANAGNORISIS_SECRET_KEY", secret_key)

    base_dir = str(tmp_path) if tmp_path is not None else tempfile.mkdtemp(prefix="anag_sec_")
    config_dir = os.path.join(base_dir, "project_config")
    os.makedirs(config_dir, exist_ok=True)

    templates_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "clients", "webapp", "templates"))
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "clients", "webapp", "static"))

    app = Flask(__name__, template_folder=templates_dir, static_folder=static_dir)
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = csrf_enabled
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SECRET_KEY"] = SecurityManager.resolve_secret_key(None)
    app.root_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    app.cfg = SimpleNamespace(main={"project_config_directory": config_dir})
    app.user_cfg = SimpleNamespace(servers=[{"name": "Local", "url": "osfs:///mnt/media/"}])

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
    db.init_app(app)
    register_auth_routes(app)

    @app.route("/search")
    def search():
        return jsonify({"query": request.args.get("q", "")})

    @app.route("/api/files", methods=["POST"])
    def files():
        return jsonify({"ok": True})

    with app.app_context():
        db.create_all()
        if create_admin:
            create_initial_admin(admin_username, admin_password, app=app)

    return app, socketio


def _login_client(app, client, username="alice", password="s3cret-password", base_url=None):
    """Sign in via POST /login so *client* carries a real server-side session cookie."""
    kwargs = {}
    if base_url is not None:
        kwargs["base_url"] = base_url
    r = client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
        **kwargs,
    )
    assert r.status_code in (302, 200), f"Login failed: {r.status_code}"
    return r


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

    def test_dangerous_proc_sys_root(self):
        assert is_dangerous_path('/proc/self/environ') is True
        assert is_dangerous_path('/sys/kernel/notes') is True
        assert is_dangerous_path('/root/.ssh/id_rsa') is True

    def test_dangerous_null_byte(self):
        assert is_dangerous_path('osfs:///mnt/media/photo.jpg\x00.png') is True
        assert is_dangerous_path('osfs:///mnt/media/photo.jpg%00.png') is True

    def test_dangerous_traversal(self):
        assert is_dangerous_path('../../../etc/passwd') is True

    def test_dangerous_encoded_traversal(self):
        assert is_dangerous_path('%2e%2e%2fetc%2fpasswd') is True

    def test_dangerous_double_encoded_traversal(self):
        assert is_dangerous_path('%252e%252e%252fsecret') is True

    def test_safe_normal_query(self):
        assert is_dangerous_path('cats') is False

    def test_safe_image_path(self):
        assert is_dangerous_path('images/holiday/photo.jpg') is False

    def test_safe_dotdot_in_filename(self):
        assert is_dangerous_path('my..song....flac') is False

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
    def client(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as c:
            _login_client(app, c)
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
# 3. Socket.IO + HTTP Session Authentication tests
# ===========================================================================

class TestSocketIOAuthentication:
    def test_http_and_socketio_polling_blocked_without_session(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            # Browser HTML GET redirects to /login; API/JSON and /socket.io get 401
            r_html = client.get('/search?q=cats', headers={'Accept': 'text/html'})
            assert r_html.status_code == 302
            assert '/login' in r_html.headers['Location']

            r_api = client.get('/search?q=cats', headers={'Accept': 'application/json'})
            assert r_api.status_code == 401

            r_sio = client.get('/socket.io/?EIO=4&transport=polling')
            assert r_sio.status_code == 401

    def test_socketio_polling_blocked_with_wrong_password(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            r_login = client.post('/login', data={'username': 'alice', 'password': 'wrong'})
            assert r_login.status_code == 200  # re-renders login with error, not redirected
            r_sio = client.get('/socket.io/?EIO=4&transport=polling')
            assert r_sio.status_code == 401

    def test_socketio_polling_allowed_with_signed_session_cookie_after_http_login(self, monkeypatch, tmp_path):
        """After signing in via /login, the HttpOnly + SameSite=Lax cookie authenticates
        both follow-up HTTP requests and /socket.io upgrades — and revoking the DB
        session cuts off access immediately."""
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            r_login = _login_client(app, client)
            set_cookie = r_login.headers.get('Set-Cookie', '')
            assert 'HttpOnly' in set_cookie
            assert 'SameSite=Lax' in set_cookie

            # Authenticated HTTP and /socket.io succeed via server-side session cookie
            assert client.get('/search?q=cats').status_code == 200
            assert client.get('/socket.io/?EIO=4&transport=polling').status_code == 200

            # Revoking the session server-side immediately invalidates both
            with app.app_context():
                revoke_all_user_sessions(1)
            assert client.get('/socket.io/?EIO=4&transport=polling').status_code == 401

    def test_socketio_rejects_cookie_forged_with_wrong_secret(self, monkeypatch, tmp_path):
        """A session cookie signed with a different secret key must be rejected."""
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)

        forger = Flask(__name__)
        forger.config['SECRET_KEY'] = 'attacker-guessed-key'
        serializer = forger.session_interface.get_signing_serializer(forger)
        forged_cookie = serializer.dumps({SESSION_TOKEN_KEY: 'forged-token'})

        with app.test_client() as client:
            r = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Cookie': f'session={forged_cookie}'},
            )
            assert r.status_code == 401

    def test_socketio_http_polling_post_body_preserved_through_wsgi_middleware(self, monkeypatch, tmp_path):
        """Verify our outer WSGI middleware does not consume wsgi.input during
        Engine.IO HTTP long-polling POST requests."""
        import json as _json
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)

        with app.test_client() as client:
            _login_client(app, client)

            # 1. Open Engine.IO polling session (returns payload like '0{"sid":"..."}')
            r_open = client.get('/socket.io/?EIO=4&transport=polling')
            assert r_open.status_code == 200
            body = r_open.get_data(as_text=True)
            assert body.startswith('0{')
            sid = _json.loads(body[1:])['sid']

            # 2. Send Socket.IO namespace connect packet ('40') via POST polling
            r_post = client.post(
                f'/socket.io/?EIO=4&transport=polling&sid={sid}',
                data='40',
                content_type='text/plain',
            )
            assert r_post.status_code == 200
            assert r_post.get_data(as_text=True).lower() == 'ok'

    def test_socketio_connect_refused_before_downstream_connect_handler_runs(self, monkeypatch, tmp_path):
        """Even when WatchdogManager registers @socketio.on('connect') AFTER
        SecurityManager.init_app(), unauthenticated clients must be refused and
        must never receive logs or module statuses."""
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)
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
        with app.test_client() as http_client:
            _login_client(app, http_client)
            auth_client = socketio.test_client(app, flask_test_client=http_client)
            assert auth_client.is_connected() is True
            assert connect_called == [True]
            received = auth_client.get_received()
            assert any(pkt['name'] == 'log_history' for pkt in received)
            auth_client.disconnect()

    def test_socketio_events_both_decorator_and_on_event_work_when_authenticated(self, monkeypatch, tmp_path):
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)

        @socketio.on('decorator_event')
        def handle_dec(data):
            return {'via': 'decorator', 'path': data.get('path')}

        def handle_on_event(data):
            return {'via': 'on_event', 'path': data.get('path')}

        socketio.on_event('method_event', handle_on_event)

        with app.test_client() as http_client:
            _login_client(app, http_client)
            client = socketio.test_client(app, flask_test_client=http_client)
            assert client.is_connected() is True
            assert client.emit('decorator_event', {'path': 'osfs:///mnt/media/a.jpg'}, callback=True) == {
                'via': 'decorator', 'path': 'osfs:///mnt/media/a.jpg',
            }
            assert client.emit('method_event', {'path': 'osfs:///mnt/media/b.jpg'}, callback=True) == {
                'via': 'on_event', 'path': 'osfs:///mnt/media/b.jpg',
            }
            client.disconnect()

    def test_unauthenticated_blocked_before_first_user_setup(self, monkeypatch, tmp_path):
        """Even on a fresh DB with zero users, anonymous access is never allowed."""
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path, create_admin=False)
        with app.test_client() as client:
            r_html = client.get('/search?q=cats', headers={'Accept': 'text/html'})
            assert r_html.status_code == 302
            assert '/setup' in r_html.headers['Location']
            assert client.get('/socket.io/?EIO=4&transport=polling').status_code == 401

        sio_client = socketio.test_client(app)
        assert sio_client.is_connected() is False


# ===========================================================================
# 4. Socket.IO Path-Traversal Guard tests
# ===========================================================================

class TestSocketIOPathTraversal:
    def test_wsgi_blocks_traversal_in_socketio_query_string(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            _login_client(app, client)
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
    def test_socketio_event_blocks_traversal_in_string_and_dict_payloads(self, monkeypatch, tmp_path, bad_path):
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        invoked = []

        @socketio.on('emit_text_page_get_file_content')
        def handle_open(data):
            invoked.append(data)
            return {'ok': True}

        socketio.on_event('emit_images_page_send_file_to_trash', lambda p: invoked.append(p) or {'ok': True})

        with app.test_client() as http_client:
            _login_client(app, http_client)
            sio_client = socketio.test_client(app, flask_test_client=http_client)
            res_dict = sio_client.emit('emit_text_page_get_file_content', {'file_path': bad_path}, callback=True)
            res_str = sio_client.emit('emit_images_page_send_file_to_trash', bad_path, callback=True)
            sio_client.disconnect()

        assert invoked == [], f"Handler should never run for malicious path: {bad_path!r}"
        assert isinstance(res_dict, dict) and 'error' in res_dict
        assert isinstance(res_str, dict) and 'error' in res_str

    def test_socketio_event_blocks_traversal_in_nested_list(self, monkeypatch, tmp_path):
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        invoked = []

        @socketio.on('emit_images_page_move_files')
        def handle_move(data):
            invoked.append(data)
            return {'ok': True}

        with app.test_client() as http_client:
            _login_client(app, http_client)
            sio_client = socketio.test_client(app, flask_test_client=http_client)
            res = sio_client.emit(
                'emit_images_page_move_files',
                {
                    'files': ['osfs:///mnt/media/images/ok.jpg', 'osfs:///mnt/media/../../etc/passwd'],
                    'target_folder': 'osfs:///mnt/media/images/dest',
                },
                callback=True,
            )
            sio_client.disconnect()

        assert invoked == []
        assert isinstance(res, dict) and 'error' in res

    def test_socketio_allows_document_content_mentioning_etc_while_checking_file_path(self, monkeypatch, tmp_path):
        """A user's note body mentioning '/etc/hosts' or '../img.png' must be saved
        normally, while a malicious file_path in the same payload is still blocked."""
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        saved = []

        @socketio.on('emit_text_page_save_file_content')
        def handle_save(data):
            saved.append(data)
            return {'ok': True}

        with app.test_client() as http_client:
            _login_client(app, http_client)
            sio_client = socketio.test_client(app, flask_test_client=http_client)

            ok_res = sio_client.emit(
                'emit_text_page_save_file_content',
                {
                    'file_path': 'osfs:///mnt/media/text/linux_notes.md',
                    'text_content': 'Edit /etc/hosts and see ../diagram.png for details.',
                },
                callback=True,
            )
            assert ok_res == {'ok': True}
            assert len(saved) == 1

            bad_res = sio_client.emit(
                'emit_text_page_save_file_content',
                {
                    'file_path': 'osfs:///mnt/media/text/../../../etc/crontab',
                    'text_content': 'harmless content',
                },
                callback=True,
            )
            assert isinstance(bad_res, dict) and 'error' in bad_res
            assert len(saved) == 1

            sio_client.disconnect()

    def test_socketio_allows_legitimate_ellipsis_filename(self, monkeypatch, tmp_path):
        app, socketio = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        opened = []

        @socketio.on('emit_music_page_get_song_details')
        def handle_song(data):
            opened.append(data)
            return {'ok': True}

        with app.test_client() as http_client:
            _login_client(app, http_client)
            sio_client = socketio.test_client(app, flask_test_client=http_client)
            res = sio_client.emit(
                'emit_music_page_get_song_details',
                {'file_path': 'osfs:///mnt/media/music/artist/....flac'},
                callback=True,
            )
            sio_client.disconnect()

        assert res == {'ok': True}
        assert len(opened) == 1


# ===========================================================================
# 5. Socket.IO CORS Origin & SECRET_KEY tests
# ===========================================================================

class TestSocketIOCORSAndSecretKey:
    def test_cross_origin_socketio_rejected_by_default(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            _login_client(app, client)
            r_evil = client.get(
                '/socket.io/?EIO=4&transport=polling',
                headers={'Origin': 'https://evil.example'},
            )
            assert r_evil.status_code == 400

    def test_same_origin_socketio_allowed_by_default(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(monkeypatch, tmp_path=tmp_path)
        with app.test_client() as client:
            _login_client(app, client, base_url='http://192.168.1.50:5001')
            r_same = client.get(
                '/socket.io/?EIO=4&transport=polling',
                base_url='http://192.168.1.50:5001',
                headers={'Origin': 'http://192.168.1.50:5001'},
            )
            assert r_same.status_code == 200

    def test_explicit_cors_allowlist_env_var(self, monkeypatch, tmp_path):
        app, _ = _build_secured_app(
            monkeypatch,
            tmp_path=tmp_path,
            cors_origins='https://anagnorisis.lan, http://192.168.1.50:5001',
        )
        with app.test_client() as client:
            _login_client(app, client)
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
        """Build a lightweight Flask app with real SecurityManager + RouteManager + auth."""
        from unittest.mock import patch
        from src.app_factory.route_manager import RouteManager

        media_dir = tmp_path / "media"
        config_dir = tmp_path / "project_config"
        yt_dir = config_dir / "modules" / "YouTube"
        media_dir.mkdir(parents=True)
        yt_dir.mkdir(parents=True)

        app = Flask(__name__)
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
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
        db.init_app(app)
        register_auth_routes(app)
        with patch("src.app_factory.route_manager.ExtensionManager.get_extension_names", return_value=[]):
            RouteManager.init_app(app)

        with app.app_context():
            db.create_all()
            admin = create_initial_admin("alice", "s3cret-password", app=app)
            raw_token = create_session(admin)

        return app, media_dir, config_dir, yt_dir, raw_token

    def _authed_client(self, app, raw_token):
        client = app.test_client()
        with client.session_transaction() as sess:
            sess[SESSION_TOKEN_KEY] = raw_token
        return client

    def test_security_headers_attached_to_responses(self, monkeypatch, tmp_path):
        app, media_dir, _, _, token = self._build_app_with_routes(monkeypatch, tmp_path)
        (media_dir / "hello.txt").write_text("hi")

        with self._authed_client(app, token) as client:
            r = client.get(f"/files/osfs://{media_dir}/hello.txt")
            assert r.status_code == 200
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("X-Frame-Options") == "DENY"
            assert r.headers.get("Referrer-Policy") == "same-origin"

    def test_files_route_authorizes_before_opening_fs(self, monkeypatch, tmp_path):
        """Unauthorized VFS URLs (including remote protocols) must be rejected
        with 403 BEFORE fs.open_fs() is ever called (no pre-auth SSRF)."""
        from unittest.mock import patch

        app, _, _, _, token = self._build_app_with_routes(monkeypatch, tmp_path)
        with patch("src.app_factory.route_manager.fs.open_fs") as mock_open:
            with self._authed_client(app, token) as client:
                r_remote = client.get("/files/webdav://192.168.1.99:6001/secret.txt")
                r_local = client.get("/files/osfs:///app/config.yaml")

            assert r_remote.status_code == 403
            assert r_local.status_code == 403
            mock_open.assert_not_called()

    def test_files_route_blocks_symlinks_hidden_dirs_and_cookies(self, monkeypatch, tmp_path):
        app, media_dir, _, yt_dir, token = self._build_app_with_routes(monkeypatch, tmp_path)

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

        with self._authed_client(app, token) as client:
            assert client.get(f"/files/osfs://{media_dir}/.git/config").status_code == 403
            assert client.get(f"/files/osfs://{symlink}").status_code == 403
            assert client.get(f"/files/osfs://{yt_dir}/cookies.txt").status_code == 403
            assert client.get(f"/files/osfs://{yt_dir}/dQw4w9WgXcQ.link.preview.jpg").status_code == 200

    def test_files_route_forces_attachment_and_sandbox_csp_for_html_and_svg(self, monkeypatch, tmp_path):
        app, media_dir, _, _, token = self._build_app_with_routes(monkeypatch, tmp_path)
        (media_dir / "evil.html").write_text("<script>alert(1)</script>")
        (media_dir / "icon.svg").write_text("<svg onload='alert(1)'/>")
        (media_dir / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0")

        with self._authed_client(app, token) as client:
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
        app, _, _, _, token = self._build_app_with_routes(monkeypatch, tmp_path)

        with self._authed_client(app, token) as client:
            assert client.get("/modules/text/main.js").status_code == 200
            assert client.get("/modules/text/serve.py").status_code == 403

    def test_websearch_url_to_filepath_strips_traversal(self, tmp_path):
        pytest.importorskip("markitdown")
        from modules.WebSearch.crawler import _url_to_filepath

        out = _url_to_filepath("https://example.com/../../etc/passwd", str(tmp_path))
        assert out.startswith(str(tmp_path.resolve()))
        assert ".." not in out

    def test_no_third_party_cdn_assets_in_templates_or_js(self):
        """Ensure Anagnorisis works 100% offline with zero third-party CDN scripts or stylesheets."""
        import re
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        webapp_static_dir = repo_root / "clients" / "webapp" / "static"
        html_roots = [
            repo_root / "clients" / "webapp" / "templates",
            repo_root / "clients" / "tv-web",
            repo_root / "modules",
        ]
        html_comment_re = re.compile(r"<!--.*?-->", re.DOTALL)
        external_asset_re = re.compile(
            r'<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["\']https?://[^"\']+["\']',
            re.IGNORECASE,
        )
        local_static_re = re.compile(
            r'<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["\'](/static/[^"\'?#]+)["\']',
            re.IGNORECASE,
        )

        offenders = []
        missing_static = []
        for root in html_roots:
            if not root.is_dir():
                continue
            for html_file in sorted(root.rglob("*.html")):
                text = html_comment_re.sub("", html_file.read_text(encoding="utf-8", errors="ignore"))
                for m in external_asset_re.finditer(text):
                    offenders.append(f"{html_file.relative_to(repo_root)}: {m.group(0)}")
                for m in local_static_re.finditer(text):
                    rel_static = m.group(1).lstrip("/")
                    sub_rel = rel_static[len("static/"):]
                    if not (webapp_static_dir / sub_rel).is_file() and not (repo_root / rel_static).is_file():
                        missing_static.append(f"{html_file.relative_to(repo_root)} -> {m.group(1)}")

        assert offenders == [], f"External CDN assets found (breaks offline use): {offenders}"
        assert missing_static == [], f"Missing vendored static assets: {missing_static}"

        song_panel = (repo_root / "clients" / "webapp" / "js" / "components" / "SongControlPanel.js").read_text(encoding="utf-8")
        assert "dummyimage.com" not in song_panel

    def test_production_gunicorn_and_wsgi_factory_available(self):
        """Verify Gunicorn + simple-websocket and the app.create_wsgi_app entry point are present."""
        import gunicorn
        import simple_websocket
        import app as app_entry

        assert hasattr(gunicorn, "__version__")
        assert hasattr(simple_websocket, "Server")
        assert callable(app_entry.create_wsgi_app)

    def test_internal_status_is_strictly_loopback_and_reports_busy_state(self, monkeypatch, tmp_path):
        """Verify /internal/status is reachable only from direct localhost (never LAN/proxy)
        and accurately reflects active tasks, important queued tasks, and video streams.
        """
        from types import SimpleNamespace
        app, _, _, _, _ = self._build_app_with_routes(monkeypatch, tmp_path)

        class _FakeTaskManager:
            def __init__(self, state):
                self._state = state
            def get_state(self):
                return self._state

        app.extensions_initialized = True
        app.task_manager = _FakeTaskManager({"active": None, "queued": []})
        app.registered_modules = {"videos": SimpleNamespace(active_transcodings={})}

        with app.test_client() as client:
            # 1. Direct localhost works without authentication and reports idle
            r_ok = client.get("/internal/status", environ_base={"REMOTE_ADDR": "127.0.0.1"})
            assert r_ok.status_code == 200
            data = r_ok.get_json()
            assert data["ok"] is True
            assert data["ready"] is True
            assert data["busy"] is False
            assert data["active_video_streams"] == 0

            # 2. Remote LAN peer is blocked with 403
            r_lan = client.get("/internal/status", environ_base={"REMOTE_ADDR": "192.168.1.50"})
            assert r_lan.status_code == 403

            # 3. Reverse-proxied request is blocked even if socket peer is 127.0.0.1
            for hdr in ("X-Forwarded-For", "X-Real-IP", "Forwarded"):
                r_proxy = client.get(
                    "/internal/status",
                    environ_base={"REMOTE_ADDR": "127.0.0.1"},
                    headers={hdr: "192.168.1.99"},
                )
                assert r_proxy.status_code == 403, f"Header {hdr} should block /internal/status"

            # 4. Active training task or active HLS video stream marks instance busy
            app.task_manager = _FakeTaskManager({
                "active": {"name": "Train: universal evaluator (alex)"},
                "queued": [{"name": "Crawl: https://example.com"}],
            })
            app.registered_modules["videos"].active_transcodings = {"stream-1": {"path": "x.mp4"}}
            r_busy = client.get("/internal/status", environ_base={"REMOTE_ADDR": "127.0.0.1"})
            assert r_busy.status_code == 200
            busy_data = r_busy.get_json()
            assert busy_data["busy"] is True
            assert busy_data["active_task"] == "Train: universal evaluator (alex)"
            assert busy_data["queued_important_tasks"] == ["Crawl: https://example.com"]
            assert busy_data["active_video_streams"] == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
