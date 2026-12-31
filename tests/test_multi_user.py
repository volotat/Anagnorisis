"""Multi-user authentication, RBAC, folder isolation, legacy adoption,
and per-user storage tests.
"""
import os
import re
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from flask import Flask
from flask_socketio import SocketIO

from src.app_factory.admin_routes import register_admin_routes
from src.app_factory.auth_routes import register_auth_routes
from src.app_factory.database_manager import DatabaseManager
from src.app_factory.event_manager import EventManager
from src.app_factory.route_manager import RouteManager
from src.app_factory.security_manager import SESSION_TOKEN_KEY, SecurityManager
from src.db_models import FilesLibrary, User, db
from src.module_helpers import register_meta_handlers
from src.task_manager import TaskManager
from src.user_context import (
    GuestPrincipal,
    get_allowed_module_names,
    get_shared_module_dir,
    get_user_allowed_roots,
    get_user_paths,
    validate_username,
)
from src.user_manager import (
    SetupAlreadyCompletedError,
    UserError,
    create_initial_admin,
    create_session,
    create_user,
    delete_user,
    set_user_active,
    set_user_folder_permissions,
    set_user_module_permissions,
)


def _extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert m, "CSRF token input not found in form HTML"
    return m.group(1)


def _build_multiuser_app(tmp_path, *, csrf_enabled=True, db_uri=None):
    media_dir = tmp_path / "media"
    (media_dir / "music" / "Jazz").mkdir(parents=True)
    (media_dir / "music" / "Private").mkdir(parents=True)
    (media_dir / "images" / "Family").mkdir(parents=True)
    (media_dir / "images" / "Secret").mkdir(parents=True)

    config_dir = tmp_path / "project_config"
    (config_dir / "modules" / "YouTube" / "CookingChannel").mkdir(parents=True, exist_ok=True)
    (config_dir / "modules" / "YouTube" / "PrivateChannel").mkdir(parents=True, exist_ok=True)
    (config_dir / "database").mkdir(parents=True, exist_ok=True)

    templates_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "clients", "webapp", "templates"))
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "clients", "webapp", "static"))

    app = Flask(__name__, template_folder=templates_dir, static_folder=static_dir)
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = csrf_enabled
    db_file = config_dir / "database" / "project.db"
    app.config["SQLALCHEMY_DATABASE_URI"] = db_uri or f"sqlite:///{db_file}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SECRET_KEY"] = SecurityManager.resolve_secret_key(None)
    app.root_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    app.cfg = SimpleNamespace(main={"project_config_directory": str(config_dir)})
    app.user_cfg = SimpleNamespace(
        servers=[{"name": "Local", "url": f"osfs://{media_dir}/"}],
    )
    app.paths = {
        "database": str(db_file),
        "migrations": str(config_dir / "database" / "migrations"),
    }
    app.extension_names = ["images", "music", "text", "videos", "train", "YouTube", "WebSearch"]
    app.multi_user_modules = {"YouTube", "WebSearch"}

    socketio = SocketIO(
        app,
        cors_allowed_origins=None,
        manage_session=False,
        monitor_clients=False,
        ping_interval=0.05,
        ping_timeout=0.05,
        path="/socket.io",
    )

    SecurityManager.init_app(app, socketio)
    DatabaseManager.init_app(app)
    register_auth_routes(app)
    register_admin_routes(app)
    with patch("src.app_factory.route_manager.ExtensionManager.get_extension_names", return_value=app.extension_names):
        RouteManager.init_app(app)
    app.task_manager = TaskManager(socketio, app)
    EventManager.init_socket_events(app, socketio)

    class _DummyMetaSearch:
        def generate_full_description(self, path, **kw):
            return "desc"
        def invalidate(self, path):
            pass

    register_meta_handlers(socketio, "images", _DummyMetaSearch())

    with app.app_context():
        db.create_all()

    return app, socketio, media_dir, config_dir


# ===========================================================================
# 1. Username portability & GuestPrincipal capability contract
# ===========================================================================

class TestUsernamesAndCapabilities:
    def test_valid_and_invalid_usernames(self):
        assert validate_username("Alex") == "alex"
        assert validate_username("mom_01") == "mom_01"
        assert validate_username("admin") == "admin"

        for bad in ("", "a", "../evil", "john doe", "user/name", "guest", "_shared", "system"):
            with pytest.raises(ValueError):
                validate_username(bad)

    def test_guest_principal_capabilities_match_demo_spec(self):
        guest = GuestPrincipal("abc123", allowed_roots=["osfs:///mnt/media/public/"])
        assert guest.is_authenticated is True
        assert guest.is_admin is False
        assert guest.is_guest is True
        assert guest.is_ephemeral is True
        assert guest.can_rate_files is True
        assert guest.can_write_files is False
        assert guest.can_edit_meta is False
        assert guest.can_train_model is False
        assert guest.can_view_task_manager is False
        assert guest.can_view_logs is False
        assert guest.can_manage_users is False


# ===========================================================================
# 2. First-user Admin setup, CSRF, and automatic legacy data adoption
# ===========================================================================

class TestInitialSetupAndLegacyAdoption:
    def test_setup_flow_with_csrf_creates_admin_and_locks_setup(self, tmp_path):
        app, _, _, config_dir = _build_multiuser_app(tmp_path, csrf_enabled=True)

        with app.test_client() as client:
            # Before any user exists, / redirects to /setup
            r_root = client.get("/", headers={"Accept": "text/html"})
            assert r_root.status_code == 302
            assert "/setup" in r_root.headers["Location"]

            # GET /setup renders form with CSRF token
            r_get = client.get("/setup")
            assert r_get.status_code == 200
            csrf_token = _extract_csrf(r_get.get_data(as_text=True))

            # POST without CSRF token is rejected (400)
            r_no_csrf = client.post(
                "/setup",
                data={"username": "alex", "password": "strong-password", "confirm_password": "strong-password"},
            )
            assert r_no_csrf.status_code == 400

            # POST with valid CSRF token creates Admin, signs them in, and creates portable folders
            r_ok = client.post(
                "/setup",
                data={
                    "csrf_token": csrf_token,
                    "username": "alex",
                    "display_name": "Alex",
                    "password": "strong-password",
                    "confirm_password": "strong-password",
                },
                follow_redirects=False,
            )
            assert r_ok.status_code == 302
            assert r_ok.headers["Location"].endswith("/")

            # Portable directories exist under project_config/users/alex/
            assert (config_dir / "users" / "alex" / "memory").is_dir()
            assert (config_dir / "users" / "alex" / "models").is_dir()
            assert (config_dir / "users" / "alex" / "modules").is_dir()

            # /setup is now permanently locked
            r_again = client.get("/setup", follow_redirects=False)
            assert r_again.status_code == 302
            assert "/login" in r_again.headers["Location"]

            with app.app_context():
                with pytest.raises(SetupAlreadyCompletedError):
                    create_initial_admin("second", "another-password", app=app)

    def test_legacy_single_user_db_and_files_adopted_by_first_admin(self, tmp_path):
        """Simulate upgrading a real pre-multi-user single-user instance:
        - Pre-existing SQLite DB with unnamed UNIQUE(hash) and NO user_id or users table
        - Pre-existing project_config/memory/ and project_config/models/universal_evaluator.pt
        - Pre-existing shared project_config/modules/YouTube/ channel file
        """
        config_dir = tmp_path / "project_config"
        db_file = config_dir / "database" / "project.db"
        db_file.parent.mkdir(parents=True)

        # Build a realistic pre-multi-user SQLite DB (no users table, no user_id column)
        con = sqlite3.connect(str(db_file))
        con.executescript("""
            CREATE TABLE files_library (
                id INTEGER PRIMARY KEY,
                hash VARCHAR,
                hash_algorithm VARCHAR,
                file_path VARCHAR,
                user_rating FLOAT,
                user_rating_date DATETIME,
                model_rating FLOAT,
                model_hash VARCHAR
            );
            INSERT INTO files_library (id, hash, hash_algorithm, file_path, user_rating)
            VALUES (1, 'deadbeef', 'xxh3_64', 'osfs:///mnt/media/music/song.mp3', 9.0);

            CREATE TABLE music_library (
                id INTEGER PRIMARY KEY,
                hash VARCHAR UNIQUE,
                hash_algorithm VARCHAR,
                file_path VARCHAR,
                user_rating FLOAT,
                user_rating_date DATETIME,
                model_rating FLOAT,
                model_hash VARCHAR,
                full_play_count INTEGER DEFAULT 0,
                skip_count INTEGER DEFAULT 0,
                last_played DATETIME
            );
            INSERT INTO music_library (id, hash, file_path, full_play_count)
            VALUES (1, 'songhash1', 'osfs:///mnt/media/music/song.mp3', 42);
        """)
        con.commit()
        con.close()

        # Pre-existing legacy memory, personal model, and shared extension data
        legacy_mem = config_dir / "memory" / "2026-01-15" / "deadbeef.md"
        legacy_mem.parent.mkdir(parents=True)
        legacy_mem.write_text("Rating: 9.0\nGreat track")

        legacy_model = config_dir / "models" / "universal_evaluator.pt"
        legacy_model.parent.mkdir(parents=True)
        legacy_model.write_bytes(b"FAKE_PT_WEIGHTS")

        shared_yt = config_dir / "modules" / "YouTube" / "Cooking" / "abc12345678.link"
        shared_yt.parent.mkdir(parents=True)
        shared_yt.write_text("---\ntitle: Pasta\n---\n")

        # Ensure MusicLibrary is registered in SQLAlchemy metadata before upgrade
        import modules.music.db_models as music_db

        app, _, _, _ = _build_multiuser_app(tmp_path, csrf_enabled=False, db_uri=f"sqlite:///{db_file}")

        # Run real DatabaseManager legacy upgrade + create_initial_admin
        with app.app_context():
            upgraded = DatabaseManager._upgrade_legacy_single_user_tables(str(db_file))
            assert upgraded is True
            db.create_all()

            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            assert admin.is_admin is True

            # 1. Legacy DB rows preserved and belong to alex
            fl_row = FilesLibrary.query.filter_by(user_id=admin.id, hash="deadbeef").first()
            assert fl_row is not None and fl_row.user_rating == 9.0

            ml_row = music_db.MusicLibrary.query.filter_by(user_id=admin.id, hash="songhash1").first()
            assert ml_row is not None and ml_row.full_play_count == 42

            # 2. Legacy memory & models moved cleanly under project_config/users/alex/
            assert (config_dir / "users" / "alex" / "memory" / "2026-01-15" / "deadbeef.md").read_text() == "Rating: 9.0\nGreat track"
            assert (config_dir / "users" / "alex" / "models" / "universal_evaluator.pt").read_bytes() == b"FAKE_PT_WEIGHTS"
            assert not legacy_mem.exists()
            assert not legacy_model.exists()

            # 3. Shared extension data stays untouched in project_config/modules/
            assert shared_yt.is_file()

            # 4. Second user can now insert a row with the SAME hash in music_library (composite uniqueness!)
            bob = create_user("bob", "bob-pass-1234", role="user", app=app)
            bob_row = music_db.MusicLibrary(user_id=bob.id, hash="songhash1", file_path="osfs:///mnt/media/music/song.mp3", full_play_count=3)
            db.session.add(bob_row)
            db.session.commit()
            assert music_db.MusicLibrary.query.filter_by(hash="songhash1").count() == 2


# ===========================================================================
# 3. Folder Isolation, Read-Only Enforcement, Admin Gates & Per-User Ratings
# ===========================================================================

class TestMultiUserIsolationAndRBAC:
    def test_new_user_starts_with_zero_folders_and_strict_isolation(self, tmp_path):
        app, socketio, media_dir, config_dir = _build_multiuser_app(tmp_path, csrf_enabled=False)

        jazz_song = media_dir / "music" / "Jazz" / "blue.mp3"
        private_song = media_dir / "music" / "Private" / "diary.mp3"
        jazz_song.write_bytes(b"ID3jazz")
        private_song.write_bytes(b"ID3private")

        yt_allowed = config_dir / "modules" / "YouTube" / "CookingChannel" / "dQw4w9WgXcQ.link.preview.jpg"
        yt_blocked = config_dir / "modules" / "YouTube" / "PrivateChannel" / "abcdefghijk.link.preview.jpg"
        yt_allowed.write_bytes(b"\xff\xd8\xff\xe0")
        yt_blocked.write_bytes(b"\xff\xd8\xff\xe0")

        with app.app_context():
            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            bob = create_user("bob", "bob-pass-1234", role="user", app=app)

            # Brand-new user has ZERO folder roots and no extra extensions
            assert get_user_allowed_roots(app, bob) == []
            assert "YouTube" not in get_allowed_module_names(app, bob, app.extension_names)
            assert "images" in get_allowed_module_names(app, bob, app.extension_names)

            # Portable per-user vs shared extension directories
            bob_paths = get_user_paths(bob, app=app, create=True)
            assert bob_paths.module_dir("YouTube").endswith("/users/bob/modules/YouTube")
            assert get_shared_module_dir("YouTube", app=app).endswith("/modules/YouTube")

            admin_id = admin.id
            bob_id = bob.id
            bob_token = create_session(bob)
            admin_token = create_session(admin)

        # Bob with zero folders cannot fetch anything from /files/ or reach /admin
        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token
            assert bob_http.get(f"/files/osfs://{jazz_song}").status_code == 403
            assert bob_http.get(f"/files/osfs://{private_song}").status_code == 403
            assert bob_http.get("/admin").status_code == 403
            assert bob_http.get("/export_database_csv").status_code == 403

        # Admin grants Bob ONLY Jazz/ and CookingChannel/ + enables YouTube
        with app.app_context():
            set_user_folder_permissions(bob_id, [
                f"osfs://{media_dir}/music/Jazz/",
                f"osfs://{config_dir}/modules/YouTube/CookingChannel/",
            ])
            set_user_module_permissions(bob_id, {"images": True, "music": True, "text": True, "videos": True, "train": True, "YouTube": True})
            from src.db_models import User, db
            bob_fresh = db.session.get(User, bob_id)
            assert "YouTube" in get_allowed_module_names(app, bob_fresh, app.extension_names)

        # Now Bob can read ONLY Jazz/ and CookingChannel/, NEVER Private/ or PrivateChannel/
        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token
            assert bob_http.get(f"/files/osfs://{jazz_song}").status_code == 200
            assert bob_http.get(f"/files/osfs://{private_song}").status_code == 403
            assert bob_http.get(f"/files/osfs://{yt_allowed}").status_code == 200
            assert bob_http.get(f"/files/osfs://{yt_blocked}").status_code == 403

            # Bob's Socket.IO checks: Task Manager blocked, .meta write blocked, rating Jazz allowed, rating Private blocked
            bob_sio = socketio.test_client(app, flask_test_client=bob_http)
            assert bob_sio.is_connected() is True

            tm_res = bob_sio.emit("task_manager_get_state", callback=True)
            assert isinstance(tm_res, dict) and "error" in tm_res

            meta_res = bob_sio.emit(
                "emit_images_page_save_external_metadata_file_content",
                {"file_path": f"osfs://{jazz_song}", "metadata_content": "hacked"},
                callback=True,
            )
            assert isinstance(meta_res, dict) and "error" in meta_res
            assert not (media_dir / "music" / "Jazz" / "blue.mp3.meta").exists()

            # Bob cannot rate a file outside his allowed folders
            bad_rate = bob_sio.emit(
                "emit_set_file_rating",
                {"file_path": f"osfs://{private_song}", "rating": 10},
                callback=True,
            )
            assert isinstance(bad_rate, dict) and "error" in bad_rate

            # Bob CAN rate a file inside his granted Jazz/ folder
            bob_sio.emit("emit_set_file_rating", {"file_path": f"osfs://{jazz_song}", "rating": 4.0})
            bob_sio.disconnect()

        # Admin also rates the exact same Jazz file with a DIFFERENT score (9.0)
        with app.test_client() as admin_http:
            with admin_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = admin_token
            assert admin_http.get("/admin").status_code == 200
            assert admin_http.get("/export_database_csv").status_code == 200
            # Verify password_hash is never leaked in CSV export
            csv_text = admin_http.get("/export_database_csv").get_data(as_text=True)
            assert "password_hash" not in csv_text
            assert "user_sessions" not in csv_text

            admin_sio = socketio.test_client(app, flask_test_client=admin_http)
            assert admin_sio.is_connected() is True
            # Admin CAN read Task Manager
            tm_admin = admin_sio.emit("task_manager_get_state", callback=True)
            assert isinstance(tm_admin, dict) and "active" in tm_admin

            # Admin CAN edit .meta
            meta_ok = admin_sio.emit(
                "emit_images_page_save_external_metadata_file_content",
                {"file_path": f"osfs://{jazz_song}", "metadata_content": "Miles Davis"},
                callback=True,
            )
            assert meta_ok == {"ok": True}
            assert (media_dir / "music" / "Jazz" / "blue.mp3.meta").read_text() == "Miles Davis"

            admin_sio.emit("emit_set_file_rating", {"file_path": f"osfs://{jazz_song}", "rating": 9.0})
            admin_sio.disconnect()

        # Verify both users' ratings coexist independently in FilesLibrary!
        with app.app_context():
            norm_jazz = f"osfs://{jazz_song}"
            alex_row = FilesLibrary.query.filter_by(user_id=admin_id, file_path=norm_jazz).first()
            bob_row = FilesLibrary.query.filter_by(user_id=bob_id, file_path=norm_jazz).first()
            assert alex_row is not None and alex_row.user_rating == 9.0
            assert bob_row is not None and bob_row.user_rating == 4.0

    def test_cannot_disable_or_delete_last_active_admin(self, tmp_path):
        app, _, _, _ = _build_multiuser_app(tmp_path, csrf_enabled=False)
        with app.app_context():
            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            with pytest.raises(UserError):
                set_user_active(admin, False)
            with pytest.raises(UserError):
                delete_user(admin.id)

            bob = create_user("bob", "bob-pass-1234", role="user", app=app)
            bob_token = create_session(bob)
            set_user_active(bob, False)

        # Disabled user is immediately blocked even with an existing cookie
        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token
            assert bob_http.get("/account", headers={"Accept": "application/json"}).status_code == 401


class TestInviteSystem:
    def test_invite_end_to_end_single_use_and_csrf(self, tmp_path):
        from datetime import datetime, timedelta
        from src.db_models import User, UserInvite, db
        from src.user_manager import list_active_invites

        app, _, _, config_dir = _build_multiuser_app(tmp_path, csrf_enabled=True)

        # Before User #1 exists, /invite/... cannot bypass /setup
        with app.test_client() as anon:
            r_pre = anon.get("/invite/fake-token", headers={"Accept": "text/html"})
            assert r_pre.status_code == 302
            assert "/setup" in r_pre.headers["Location"]

        # Create initial Admin via /setup and sign in
        with app.test_client() as admin_client:
            setup_html = admin_client.get("/setup").get_data(as_text=True)
            csrf = _extract_csrf(setup_html)
            r_setup = admin_client.post("/setup", data={
                "csrf_token": csrf,
                "username": "alex",
                "display_name": "Alex",
                "password": "admin-password-123",
                "confirm_password": "admin-password-123",
            })
            assert r_setup.status_code == 302

            # Admin opens /admin and creates a 24h invite link (no initial password!)
            admin_html = admin_client.get("/admin").get_data(as_text=True)
            assert "/admin/invites/create" in admin_html
            assert "/admin/users/create" not in admin_html
            admin_csrf = _extract_csrf(admin_html)

            r_create = admin_client.post("/admin/invites/create", data={
                "csrf_token": admin_csrf,
                "note": "For Mom",
                "role": "user",
            })
            assert r_create.status_code == 302
            # Raw invite secret must NEVER appear in redirect query string
            assert "/invite/" not in r_create.headers["Location"]

            # Next GET /admin shows the one-time copyable invite link
            panel_once = admin_client.get("/admin").get_data(as_text=True)
            m = re.search(r'id="created-invite-url"[^>]*value="([^"]+)"', panel_once)
            assert m, "Newly created invite link not shown on /admin"
            invite_url = m.group(1)
            raw_token = invite_url.rsplit("/invite/", 1)[1]
            assert len(raw_token) >= 32
            assert "For Mom" in panel_once

            # Reloading /admin must NOT reveal the raw token again
            panel_twice = admin_client.get("/admin").get_data(as_text=True)
            assert raw_token not in panel_twice
            assert "For Mom" in panel_twice  # Still listed in Pending Invites

            # Admin opening their own invite while signed in cannot overwrite session
            r_self = admin_client.post(f"/invite/{raw_token}", data={
                "csrf_token": _extract_csrf(panel_twice),
                "username": "hijack",
                "password": "other-password-123",
                "confirm_password": "other-password-123",
            })
            assert r_self.status_code == 200
            assert "currently signed in" in r_self.get_data(as_text=True).lower()

            # Raw token is hashed in DB and user_invites is excluded from CSV export
            with app.app_context():
                inv = UserInvite.query.one()
                assert inv.token_hash != raw_token
                ttl_hours = (inv.expires_at - inv.created_at).total_seconds() / 3600.0
                assert 23.9 <= ttl_hours <= 24.05
                assert inv.used_at is None
                assert len(list_active_invites()) == 1

            csv_text = admin_client.get("/export_database_csv").get_data(as_text=True)
            assert "user_invites" not in csv_text
            assert raw_token not in csv_text

        # Invited user opens the link unauthenticated and registers their own password
        with app.test_client() as mom_client:
            r_inv_get = mom_client.get(f"/invite/{raw_token}")
            assert r_inv_get.status_code == 200
            assert r_inv_get.headers.get("Cache-Control") == "no-store"
            assert r_inv_get.headers.get("Referrer-Policy") == "no-referrer"
            inv_csrf = _extract_csrf(r_inv_get.get_data(as_text=True))

            r_accept = mom_client.post(f"/invite/{raw_token}", data={
                "csrf_token": inv_csrf,
                "username": "mom",
                "display_name": "Mom",
                "password": "moms-own-password-99",
                "confirm_password": "moms-own-password-99",
            })
            assert r_accept.status_code == 302
            assert r_accept.headers["Location"].endswith("/")

            # Newly registered user is signed in, read-only, has zero folders, and cannot access /admin
            assert mom_client.get("/account").status_code == 200
            assert mom_client.get("/admin").status_code == 403
            assert mom_client.post("/admin/invites/create", data={
                "csrf_token": _extract_csrf(mom_client.get("/account").get_data(as_text=True)),
                "role": "admin",
            }).status_code == 403

        # Portable directory created & zero folders granted by default
        assert (config_dir / "users" / "mom" / "memory").is_dir()
        assert (config_dir / "users" / "mom" / "models").is_dir()
        assert (config_dir / "users" / "mom" / "modules").is_dir()
        with app.app_context():
            mom_user = User.query.filter_by(username="mom").one()
            assert mom_user.role == "user"
            assert get_user_allowed_roots(app, mom_user) == []
            assert len(list_active_invites()) == 0

        # Reusing the same single-use invite link fails with 410 Gone
        with app.test_client() as stranger:
            assert stranger.get(f"/invite/{raw_token}").status_code == 410
            assert stranger.get("/invite/nonexistent-token-123").status_code == 410

    def test_invite_expiry_and_admin_revocation(self, tmp_path):
        from datetime import datetime, timedelta
        from src.db_models import UserInvite, db
        from src.user_manager import create_invite, get_valid_invite, list_active_invites

        app, _, _, _ = _build_multiuser_app(tmp_path, csrf_enabled=False)
        with app.app_context():
            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            admin_token = create_session(admin)

            inv_exp, tok_exp = create_invite(created_by_user_id=admin.id, role="user", note="Expired")
            inv_rev, tok_rev = create_invite(created_by_user_id=admin.id, role="user", note="Revoked")
            inv_rev_id = inv_rev.id

            # Expire the first invite past 24h
            inv_exp.expires_at = datetime.utcnow() - timedelta(minutes=1)
            db.session.commit()

            assert get_valid_invite(tok_exp) is None
            assert get_valid_invite(tok_rev) is not None
            assert len(list_active_invites()) == 1

        # Expired invite returns 410
        with app.test_client() as anon:
            assert anon.get(f"/invite/{tok_exp}").status_code == 410
            assert anon.get(f"/invite/{tok_rev}").status_code == 200

        # Admin revokes the second invite via POST /admin/invites/<id>/revoke
        with app.test_client() as admin_client:
            with admin_client.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = admin_token
            r_rev = admin_client.post(f"/admin/invites/{inv_rev_id}/revoke")
            assert r_rev.status_code == 302

        with app.test_client() as anon:
            assert anon.get(f"/invite/{tok_rev}").status_code == 410
        with app.app_context():
            assert list_active_invites() == []


class TestUnifiedFilesModule:
    def test_files_module_all_non_sidecar_types_isolation_filtering_and_download(self, tmp_path, monkeypatch):
        """Verify the unified 'files' module:
        - Lists all non-sidecar file types (images, audio, videos, text, documents, other)
        - Excludes .meta, .preview.png, .preview.jpg sidecars
        - Enforces per-user folder isolation (0 folders by default, only granted folders after)
        - Filters accurately by media_type_filter
        - Supports ?download=1 on /files/<path>
        - Blocks non-admin move/delete while allowing Admin move
        """
        from omegaconf import OmegaConf
        from types import SimpleNamespace
        from anagnorisis_core.media.media_types import bundled_media_types_dir
        import modules.files.serve as files_serve
        from src.file_manager import FileManager
        from src.db_models import FilesLibrary

        app, socketio, media_dir, config_dir = _build_multiuser_app(tmp_path, csrf_enabled=False)

        # Populate a realistic mix of file types + sidecars across allowed & private folders
        (media_dir / "images" / "Family" / "pic.jpg").write_bytes(b"\xff\xd8\xff\xe0")
        (media_dir / "images" / "Family" / "pic.jpg.meta").write_text("family beach trip")
        (media_dir / "images" / "Family" / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        (media_dir / "images" / "Family" / "clip.mp4.preview.png").write_bytes(b"\x89PNG\r\n")
        (media_dir / "images" / "Family" / "notes.txt").write_text("hello world note")
        (media_dir / "images" / "Family" / "manual.pdf").write_bytes(b"%PDF-1.4\n")
        (media_dir / "images" / "Family" / "archive.zip").write_bytes(b"PK\x03\x04")
        (media_dir / "music" / "Jazz" / "track.mp3").write_bytes(b"ID3jazz")
        (media_dir / "music" / "Private" / "secret.txt").write_text("top secret")
        (media_dir / "images" / "Secret" / "hidden_pic.jpg").write_bytes(b"\xff\xd8\xff\xe0")

        # Load bundled media_types taxonomy and wire a lightweight FilesModuleServer
        mt_cfg = OmegaConf.load(os.path.join(bundled_media_types_dir(), "media_types.yaml"))
        cfg = OmegaConf.merge(mt_cfg, OmegaConf.create({
            "main": {
                "project_config_directory": str(config_dir),
                "cache_path": str(config_dir / "cache"),
                "embedding_models_path": str(config_dir / "models"),
            }
        }))
        app.cfg = cfg
        app.user_cfg = OmegaConf.create({
            "servers": [{"name": "Local", "url": f"osfs://{media_dir}/"}],
        })

        # Avoid loading GPU ML models in CPU unit test: stub _UnifiedContentEngine & MetadataSearch
        class _DummyEngine:
            model_hash = None
            embedding_dim = 8
            def initiate(self, *_a, **_kw): pass
            def get_file_hash(self, fp): return f"h:{os.path.basename(fp)}"
            def get_metadata(self, fp): return {}
            def process_text(self, q): return None
            def process_files(self, files, **_kw): return [[] for _ in files]
            def compare(self, embs, q): return [float("nan")] * len(embs)

        class _DummyMetadataSearch:
            def invalidate(self, *_a, **_kw): pass
            def generate_full_description(self, fp, **_kw): return f"desc:{fp}"

        monkeypatch.setattr(files_serve, "_UnifiedContentEngine", lambda _cfg: _DummyEngine())
        monkeypatch.setattr(files_serve, "get_metadata_search", lambda _cfg: _DummyMetadataSearch())
        monkeypatch.setenv("ALLOW_FILE_DELETION", "true")

        server = files_serve.register_module(app, socketio, cfg, app.root_folder)
        assert files_serve.SUPPORTS_MULTI_USER is True

        with app.app_context():
            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            bob = create_user("bob", "bob-pass-1234", role="user", app=app)
            bob_id = bob.id
            admin_token = create_session(admin)
            bob_token = create_session(bob)
            assert "files" in get_allowed_module_names(app, bob, app.extension_names + ["files"])

        # 1. Bob with ZERO granted folders sees 0 files in unified /files
        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token
            bob_sio = socketio.test_client(app, flask_test_client=bob_http)
            res_empty = bob_sio.emit("emit_files_page_get_files", {"path": ""}, callback=True)
            assert res_empty["total_files"] == 0
            assert res_empty["files_data"] == []
            bob_sio.disconnect()

        # 2. Admin grants Bob ONLY images/Family/ and music/Jazz/
        with app.app_context():
            set_user_folder_permissions(bob_id, [
                f"osfs://{media_dir}/images/Family/",
                f"osfs://{media_dir}/music/Jazz/",
            ])

        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token

            # Check ?download=1 forces Content-Disposition: attachment while default stays inline
            pic_url = f"/files/osfs://{media_dir}/images/Family/pic.jpg"
            r_inline = bob_http.get(pic_url)
            assert r_inline.status_code == 200
            assert "attachment" not in r_inline.headers.get("Content-Disposition", "").lower()
            r_dl = bob_http.get(pic_url + "?download=1")
            assert r_dl.status_code == 200
            assert "attachment" in r_dl.headers.get("Content-Disposition", "").lower()

            bob_sio = socketio.test_client(app, flask_test_client=bob_http)
            res_all = bob_sio.emit("emit_files_page_get_files", {"path": "", "media_type_filter": "all"}, callback=True)
            names = {item["base_name"] for item in res_all["files_data"]}
            # All 6 non-sidecar files from Family/ + Jazz/ appear; NO sidecars and NO Secret/Private!
            assert names == {"pic.jpg", "clip.mp4", "notes.txt", "manual.pdf", "archive.zip", "track.mp3"}

            # Verify sidecar metadata detection on pic.jpg and video preview detection on clip.mp4
            by_name = {item["base_name"]: item for item in res_all["files_data"]}
            assert by_name["pic.jpg"]["has_meta"] is True
            assert by_name["pic.jpg"]["file_info"]["media_type"] == "images"
            assert by_name["clip.mp4"]["file_info"]["media_type"] == "videos"
            assert by_name["clip.mp4"]["file_info"].get("preview_path", "").endswith("clip.mp4.preview.png")
            assert by_name["notes.txt"]["file_info"]["preview_text"] == "hello world note"
            assert by_name["manual.pdf"]["file_info"]["media_type"] == "documents"
            assert by_name["archive.zip"]["file_info"]["media_type"] == "other"
            assert by_name["track.mp3"]["file_info"]["media_type"] == "audio"

            # Verify media_type_filter narrows accurately
            for mtype, expected in [
                ("images", {"pic.jpg"}),
                ("audio", {"track.mp3"}),
                ("videos", {"clip.mp4"}),
                ("text", {"notes.txt"}),
                ("documents", {"manual.pdf"}),
                ("other", {"archive.zip"}),
            ]:
                r_filt = bob_sio.emit("emit_files_page_get_files", {"path": "", "media_type_filter": mtype}, callback=True)
                assert {i["base_name"] for i in r_filt["files_data"]} == expected

            # Non-admin user is blocked from moving or deleting files
            move_blocked = bob_sio.emit(
                "emit_files_page_move_files",
                {"files": [f"osfs://{media_dir}/images/Family/pic.jpg"], "target_folder": f"osfs://{media_dir}/music/Jazz/"},
                callback=True,
            )
            assert isinstance(move_blocked, dict) and "error" in move_blocked
            trash_blocked = bob_sio.emit(
                "emit_files_page_send_files_to_trash",
                [f"osfs://{media_dir}/images/Family/pic.jpg"],
                callback=True,
            )
            assert isinstance(trash_blocked, dict) and "error" in trash_blocked
            assert (media_dir / "images" / "Family" / "pic.jpg").is_file()
            bob_sio.disconnect()

        # 3. Admin sees ALL 8 non-sidecar files (including Secret/ and Private/) and CAN move a file + .meta
        with app.test_client() as admin_http:
            with admin_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = admin_token
            admin_sio = socketio.test_client(app, flask_test_client=admin_http)
            res_admin = admin_sio.emit("emit_files_page_get_files", {"path": ""}, callback=True)
            admin_names = {item["base_name"] for item in res_admin["files_data"]}
            assert admin_names == {
                "pic.jpg", "clip.mp4", "notes.txt", "manual.pdf",
                "archive.zip", "track.mp3", "secret.txt", "hidden_pic.jpg",
            }
            move_ok = admin_sio.emit(
                "emit_files_page_move_files",
                {"files": [f"osfs://{media_dir}/images/Family/pic.jpg"], "target_folder": f"osfs://{media_dir}/music/Jazz/"},
                callback=True,
            )
            assert move_ok.get("ok") is True and move_ok.get("moved_count") == 1
            assert (media_dir / "music" / "Jazz" / "pic.jpg").is_file()
            assert (media_dir / "music" / "Jazz" / "pic.jpg.meta").read_text() == "family beach trip"
            admin_sio.disconnect()

    def test_files_remote_server_management_admin_only_and_shared_live(self, tmp_path, monkeypatch):
        """Verify Admin-only add/edit/remove remote servers in 'files':
        - Blocked for non-admin users
        - Rejects local/unsafe schemes (osfs://, file://) and '..' traversal
        - Protects built-in Local server from edit/delete
        - Redacts credentials in UI list and preserves them when editing name only
        - Persists to project_config/config.yaml and propagates in-place to other modules' FileManagers
        - Prunes orphaned UserFolderPermission rows when a remote server is removed
        """
        from omegaconf import OmegaConf
        from anagnorisis_core.media.media_types import bundled_media_types_dir
        import modules.files.serve as files_serve
        from src.file_manager import FileManager
        from src.db_models import FilesLibrary, UserFolderPermission

        app, socketio, media_dir, config_dir = _build_multiuser_app(tmp_path, csrf_enabled=False)

        mt_cfg = OmegaConf.load(os.path.join(bundled_media_types_dir(), "media_types.yaml"))
        user_cfg_file = config_dir / "config.yaml"
        cfg = OmegaConf.merge(mt_cfg, OmegaConf.create({
            "main": {
                "project_config_directory": str(config_dir),
                "user_config_path": str(user_cfg_file),
                "cache_path": str(config_dir / "cache"),
                "embedding_models_path": str(config_dir / "models"),
            }
        }))
        app.cfg = cfg
        app.paths["user_config"] = str(user_cfg_file)
        app.user_cfg = OmegaConf.create({
            "servers": [{"name": "Local", "url": f"osfs://{media_dir}/"}],
        })
        OmegaConf.save(app.user_cfg, str(user_cfg_file))

        class _DummyEngine:
            model_hash = None
            embedding_dim = 8
            def initiate(self, *_a, **_kw): pass
            def get_file_hash(self, fp): return f"h:{os.path.basename(fp)}"
            def get_metadata(self, fp): return {}

        class _DummyMetadataSearch:
            def invalidate(self, *_a, **_kw): pass
            def generate_full_description(self, fp, **_kw): return ""

        monkeypatch.setattr(files_serve, "_UnifiedContentEngine", lambda _cfg: _DummyEngine())
        monkeypatch.setattr(files_serve, "get_metadata_search", lambda _cfg: _DummyMetadataSearch())

        files_serve.register_module(app, socketio, cfg, app.root_folder)

        # Simulate another module's FileManager (e.g. Images) initialized before server edits
        other_fm = FileManager(
            app=app,
            cfg=cfg,
            media_directory=f"osfs://{media_dir}/images/",
            engine=_DummyEngine(),
            module_name="images",
            media_formats=[".jpg"],
            socketio=socketio,
            db_schema=FilesLibrary,
        )

        with app.app_context():
            admin = create_initial_admin("alex", "admin-pass-123", app=app)
            bob = create_user("bob", "bob-pass-1234", role="user", app=app)
            bob_id = bob.id
            admin_token = create_session(admin)
            bob_token = create_session(bob)

        # 1. Non-admin is blocked from all server management events
        with app.test_client() as bob_http:
            with bob_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = bob_token
            bob_sio = socketio.test_client(app, flask_test_client=bob_http)
            for ev, payload in [
                ("emit_files_page_list_servers", {}),
                ("emit_files_page_add_server", {"name": "Evil", "url": "webdav://192.168.1.99:6001/"}),
                ("emit_files_page_update_server", {"old_name": "Local", "name": "Hacked", "url": "webdav://192.168.1.99:6001/"}),
                ("emit_files_page_remove_server", {"name": "Local"}),
                ("emit_files_page_test_server", {"url": "webdav://192.168.1.99:6001/"}),
            ]:
                resp = bob_sio.emit(ev, payload, callback=True)
                assert isinstance(resp, dict) and "error" in resp, f"Expected error for non-admin {ev}"
            bob_sio.disconnect()

        # 2. Admin server CRUD + validation + credential redaction + live inheritance + grant cleanup
        with app.test_client() as admin_http:
            with admin_http.session_transaction() as sess:
                sess[SESSION_TOKEN_KEY] = admin_token
            admin_sio = socketio.test_client(app, flask_test_client=admin_http)

            # Reject local/unsafe schemes and built-in Local removal
            assert "error" in admin_sio.emit("emit_files_page_add_server", {"name": "Root", "url": "osfs:///etc/"}, callback=True)
            assert "error" in admin_sio.emit("emit_files_page_add_server", {"name": "File", "url": "file:///etc/"}, callback=True)
            assert "error" in admin_sio.emit("emit_files_page_add_server", {"name": "Bad", "url": "webdav://192.168.1.50:6001/../../etc"}, callback=True)
            assert "error" in admin_sio.emit("emit_files_page_remove_server", {"name": "Local"}, callback=True)
            assert "error" in admin_sio.emit("emit_files_page_update_server", {"old_name": "Local", "name": "Renamed", "url": "webdav://192.168.1.50:6001/"}, callback=True)

            # Add a valid remote WebDAV server with credentials
            add_res = admin_sio.emit("emit_files_page_add_server", {
                "name": "Home NAS",
                "url": "webdav://alice:supersecret@192.168.1.50:6001/Shared",
            }, callback=True)
            assert add_res["ok"] is True
            nas_row = next(s for s in add_res["servers"] if s["name"] == "Home NAS")
            assert "supersecret" not in nas_row["display_url"]
            assert nas_row["has_credentials"] is True

            # Verify live propagation to other_fm (other modules inherit without restart!)
            assert any(s.name == "Home NAS" for s in other_fm.servers)
            assert any(s.name == "Home NAS" for s in other_fm._walker.servers)

            # Verify persisted on disk in project_config/config.yaml
            saved_cfg = OmegaConf.load(str(user_cfg_file))
            assert len(saved_cfg.servers) == 2
            assert saved_cfg.servers[1].url == "webdav://alice:supersecret@192.168.1.50:6001/Shared/"

            # Edit only the server name, passing back the redacted display_url -> credentials preserved!
            upd_res = admin_sio.emit("emit_files_page_update_server", {
                "old_name": "Home NAS",
                "name": "Family NAS",
                "url": nas_row["display_url"],
            }, callback=True)
            assert upd_res["ok"] is True
            saved_cfg2 = OmegaConf.load(str(user_cfg_file))
            assert saved_cfg2.servers[1].name == "Family NAS"
            assert saved_cfg2.servers[1].url == "webdav://alice:supersecret@192.168.1.50:6001/Shared/"
            assert any(s.name == "Family NAS" for s in other_fm.servers)

            # Grant Bob a folder on the remote server, then remove the server -> grant pruned!
            with app.app_context():
                set_user_folder_permissions(bob_id, [
                    f"osfs://{media_dir}/music/Jazz/",
                    "webdav://alice:supersecret@192.168.1.50:6001/Shared/Movies/",
                ])
                assert UserFolderPermission.query.filter_by(user_id=bob_id).count() == 2

            rm_res = admin_sio.emit("emit_files_page_remove_server", {"name": "Family NAS"}, callback=True)
            assert rm_res["ok"] is True
            assert len(rm_res["servers"]) == 1
            assert len(other_fm.servers) == 1
            saved_cfg3 = OmegaConf.load(str(user_cfg_file))
            assert len(saved_cfg3.servers) == 1
            with app.app_context():
                remaining_grants = [r.root_url for r in UserFolderPermission.query.filter_by(user_id=bob_id).all()]
                assert len(remaining_grants) == 1 and remaining_grants[0].startswith("osfs://")

            admin_sio.disconnect()
