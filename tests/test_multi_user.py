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

    templates_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "modules"))
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "static"))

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
