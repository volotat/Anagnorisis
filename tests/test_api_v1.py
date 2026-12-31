"""Tests for src/api_v1/ — Bearer auth, TV device pairing, CORS/CSRF rules,
dynamic multi-module endpoints, thumbnails, Range streaming, ratings, and /tv.
"""
import io
import os
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from flask import Flask
from flask_socketio import SocketIO
from omegaconf import OmegaConf
from PIL import Image

from src.api_v1 import register_api_v1
from src.app_factory.admin_routes import register_admin_routes
from src.app_factory.auth_routes import register_auth_routes
from src.app_factory.database_manager import DatabaseManager
from src.app_factory.event_manager import EventManager
from src.app_factory.route_manager import RouteManager
from src.app_factory.security_manager import SecurityManager
from src.db_models import FilesLibrary, db
from src.task_manager import TaskManager
from src.user_manager import (
    create_initial_admin,
    create_user,
    set_user_folder_permissions,
)


def _extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert m, "CSRF token input not found in HTML form"
    return m.group(1)


def _build_api_test_app(tmp_path):
    media_dir = tmp_path / "media"
    (media_dir / "images" / "Family").mkdir(parents=True)
    (media_dir / "images" / "Private").mkdir(parents=True)
    (media_dir / "text" / "Notes").mkdir(parents=True)
    (media_dir / "videos" / "Clips").mkdir(parents=True)

    # Create sample image (1200x800) for thumbnail resize test
    img_path = media_dir / "images" / "Family" / "sunset.jpg"
    Image.new("RGB", (1200, 800), color=(220, 120, 60)).save(img_path, format="JPEG")

    secret_img = media_dir / "images" / "Private" / "secret.jpg"
    Image.new("RGB", (400, 400), color=(30, 30, 30)).save(secret_img, format="JPEG")

    note_path = media_dir / "text" / "Notes" / "hello.md"
    note_path.write_text("# Hello TV\n\nThis is a sample markdown note.\n", encoding="utf-8")

    video_path = media_dir / "videos" / "Clips" / "sample.mp4"
    video_path.write_bytes(b"0123456789" * 100)  # 1000 bytes for Range request test

    config_dir = tmp_path / "project_config"
    (config_dir / "database").mkdir(parents=True, exist_ok=True)
    (config_dir / "cache").mkdir(parents=True, exist_ok=True)

    root_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    templates_dir = os.path.join(root_folder, "clients", "webapp", "templates")
    static_dir = os.path.join(root_folder, "clients", "webapp", "static")

    app = Flask(__name__, template_folder=templates_dir, static_folder=static_dir)
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = True
    db_file = config_dir / "database" / "project.db"
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SECRET_KEY"] = SecurityManager.resolve_secret_key(None)
    app.root_folder = root_folder
    app.cfg = OmegaConf.create({
        "main": {
            "project_config_directory": str(config_dir),
            "cache_path": str(config_dir / "cache"),
        }
    })
    app.user_cfg = SimpleNamespace(
        servers=[{"name": "Local", "url": f"osfs://{media_dir}/"}],
    )
    app.paths = {
        "database": str(db_file),
        "migrations": str(config_dir / "database" / "migrations"),
    }
    app.extension_names = ["WebSearch", "videos", "text", "music", "images", "files", "train", "YouTube"]
    app.multi_user_modules = {"YouTube", "WebSearch"}
    app.extensions_initialized = True
    app.registered_modules = {}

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
    register_api_v1(app)
    with patch("src.app_factory.route_manager.ExtensionManager.get_extension_names", return_value=app.extension_names):
        RouteManager.init_app(app)
    app.task_manager = TaskManager(socketio, app)
    EventManager.init_socket_events(app, socketio)

    # Register stub handlers for images & external YouTube so /api/v1/modules + /home work
    class _StubImagesModule:
        def handle_get_folders(self, data):
            return {
                "folder_path": data.get("path", ""),
                "folders": {
                    "display_name": "All Files",
                    "full_path": "/",
                    "type": "root",
                    "subfolders": [],
                },
            }

        def handle_get_files(self, data):
            return {
                "total_files": 1,
                "unindexed_count": 0,
                "files_data": [
                    {
                        "file_path": f"osfs://{img_path}",
                        "base_name": "sunset.jpg",
                        "file_size": "12 KB",
                        "file_info": {
                            "user_rating": 8.0,
                            "model_rating": 7.5,
                            "resolution": "1200x800",
                        },
                    }
                ],
            }

    app.registered_modules["images"] = _StubImagesModule()

    # Simulate external YouTube module registering handlers via @socketio.on
    @socketio.on("emit_youtube_page_get_folders")
    def _yt_folders(data):
        return {"folder_path": "", "folders": {"display_name": "YouTube", "full_path": "/", "subfolders": []}}

    @socketio.on("emit_youtube_page_get_files")
    def _yt_files(data):
        return {
            "total_files": 1,
            "files_data": [
                {
                    "file_path": "TechChannel/dQw4w9WgXcQ.link",
                    "base_name": "dQw4w9WgXcQ.link",
                    "file_info": {
                        "title": "Demo Homelab Video",
                        "author": "TechChannel",
                        "youtube_id": "dQw4w9WgXcQ",
                        "duration": "10:15",
                        "user_rating": 9.0,
                    },
                }
            ],
        }

    with app.app_context():
        db.create_all()
        admin = create_initial_admin(username="alex", password="admin-password-123", display_name="Alex", app=app)
        alice = create_user(username="alice", password="alice-password-123", role="user", display_name="Alice", app=app)
        set_user_folder_permissions(alice.id, [
            f"osfs://{media_dir}/images/Family/",
            f"osfs://{media_dir}/text/Notes/",
            f"osfs://{media_dir}/videos/Clips/",
        ])

    return app, {
        "media_dir": media_dir,
        "img_path": f"osfs://{img_path}",
        "secret_img": f"osfs://{secret_img}",
        "note_path": f"osfs://{note_path}",
        "video_path": f"osfs://{video_path}",
    }


class TestApiV1AuthAndPairing:
    def test_ping_public_and_cors_is_bearer_only(self, tmp_path):
        app, _ = _build_api_test_app(tmp_path)
        client = app.test_client()

        resp = client.get("/api/v1/ping", headers={"Origin": "null"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["ok"] is True
        assert body["app"] == "Anagnorisis"
        assert body["has_users"] is True
        assert resp.headers.get("Access-Control-Allow-Origin") == "*"
        # Never advertise Allow-Credentials on wildcard CORS (keeps cookies safe)
        assert "Access-Control-Allow-Credentials" not in resp.headers

        opt = client.options("/api/v1/auth/login", headers={"Origin": "null"})
        assert opt.status_code == 204
        assert opt.headers.get("Access-Control-Allow-Origin") == "*"

    def test_bearer_login_me_and_logout_revocation(self, tmp_path):
        app, _ = _build_api_test_app(tmp_path)
        client = app.test_client()

        bad = client.post("/api/v1/auth/login", json={"username": "alex", "password": "wrong"})
        assert bad.status_code == 401

        ok = client.post("/api/v1/auth/login", json={
            "username": "alex",
            "password": "admin-password-123",
            "device_name": "Samsung Smart TV",
        })
        assert ok.status_code == 200
        token = ok.get_json()["token"]
        assert token

        headers = {"Authorization": f"Bearer {token}"}
        me = client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.get_json()["user"]["username"] == "alex"
        assert me.get_json()["auth_method"] == "bearer"

        # Logout revokes the token immediately
        out = client.post("/api/v1/auth/logout", headers=headers)
        assert out.status_code == 200
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 401

    def test_tv_device_pairing_flow_via_account_page(self, tmp_path):
        app, _ = _build_api_test_app(tmp_path)
        tv_client = app.test_client()
        browser_client = app.test_client()

        # 1. TV starts pairing
        start = tv_client.post("/api/v1/auth/device/start", json={"device_name": "Living Room TV"})
        assert start.status_code == 200
        sdata = start.get_json()
        device_code = sdata["device_code"]
        user_code = sdata["user_code"]
        assert re.match(r"^[A-Z0-9]{3}-[A-Z0-9]{3}$", user_code)

        # 2. Polling before approval returns pending
        poll1 = tv_client.post("/api/v1/auth/device/poll", json={"device_code": device_code})
        assert poll1.status_code == 200
        assert poll1.get_json()["status"] == "pending"

        # 3. User signs into browser /login and approves the code on /account
        login_page = browser_client.get("/login")
        csrf = _extract_csrf(login_page.get_data(as_text=True))
        r = browser_client.post("/login", data={
            "csrf_token": csrf,
            "username": "alex",
            "password": "admin-password-123",
        }, follow_redirects=False)
        assert r.status_code == 302

        acct_page = browser_client.get("/account")
        acct_csrf = _extract_csrf(acct_page.get_data(as_text=True))
        approve = browser_client.post("/account", data={
            "csrf_token": acct_csrf,
            "action": "pair_device",
            "pair_code": user_code.lower().replace("-", " "),
        })
        assert approve.status_code == 200
        assert "Living Room TV" in approve.get_data(as_text=True)

        # 4. TV polls and receives the one-time Bearer token
        poll2 = tv_client.post("/api/v1/auth/device/poll", json={"device_code": device_code})
        assert poll2.status_code == 200
        pdata = poll2.get_json()
        assert pdata["status"] == "approved"
        assert pdata["user"]["username"] == "alex"
        tv_token = pdata["token"]
        assert tv_token

        # 5. Re-polling the same device_code fails (single-read)
        poll3 = tv_client.post("/api/v1/auth/device/poll", json={"device_code": device_code})
        assert poll3.status_code == 410

        # 6. TV token accesses /api/v1/auth/me cleanly
        me = tv_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tv_token}"})
        assert me.status_code == 200
        assert me.get_json()["user"]["username"] == "alex"


class TestApiV1SecurityMediaAndModules:
    def test_cookie_post_requires_csrf_while_bearer_does_not(self, tmp_path):
        app, paths = _build_api_test_app(tmp_path)
        browser = app.test_client()
        tv = app.test_client()

        # Browser login (cookie session)
        csrf = _extract_csrf(browser.get("/login").get_data(as_text=True))
        browser.post("/login", data={
            "csrf_token": csrf,
            "username": "alice",
            "password": "alice-password-123",
        })

        # Cookie POST without X-CSRFToken must be rejected
        no_csrf = browser.post("/api/v1/media/rate", json={
            "module": "images",
            "file_path": paths["img_path"],
            "rating": 8,
        })
        assert no_csrf.status_code == 400

        # Fetching CSRF token from /api/v1/auth/me allows cookie POST
        api_csrf = browser.get("/api/v1/auth/me").get_json()["csrf_token"]
        with_csrf = browser.post(
            "/api/v1/media/rate",
            headers={"X-CSRFToken": api_csrf},
            json={"module": "images", "file_path": paths["img_path"], "rating": 8},
        )
        assert with_csrf.status_code == 200
        assert with_csrf.get_json()["rating"] == 8.0

        # Bearer POST works without CSRF header
        token = tv.post("/api/v1/auth/login", json={
            "username": "alice",
            "password": "alice-password-123",
        }).get_json()["token"]
        bearer_rate = tv.post(
            "/api/v1/media/rate",
            headers={"Authorization": f"Bearer {token}"},
            json={"module": "images", "file_path": paths["img_path"], "rating": 9},
        )
        assert bearer_rate.status_code == 200
        assert bearer_rate.get_json()["rating"] == 9.0

        # Query-string ?api_key is NEVER accepted on non-media / write endpoints
        api_key_abuse = tv.get(f"/api/v1/auth/me?api_key={token}")
        assert api_key_abuse.status_code == 401

    def test_modules_home_isolation_thumbnails_range_stream_and_reader(self, tmp_path):
        app, paths = _build_api_test_app(tmp_path)
        client = app.test_client()

        admin_tok = client.post("/api/v1/auth/login", json={
            "username": "alex", "password": "admin-password-123",
        }).get_json()["token"]
        alice_tok = client.post("/api/v1/auth/login", json={
            "username": "alice", "password": "alice-password-123",
        }).get_json()["token"]

        admin_h = {"Authorization": f"Bearer {admin_tok}"}
        alice_h = {"Authorization": f"Bearer {alice_tok}"}

        # Modules list excludes 'train' and includes dynamic external YouTube for admin
        admin_mods = [m["name"] for m in client.get("/api/v1/modules", headers=admin_h).get_json()["modules"]]
        assert "train" not in admin_mods
        assert "YouTube" in admin_mods
        assert "images" in admin_mods

        # Non-admin without YouTube module permission gets 403 on YouTube
        assert client.get("/api/v1/modules/YouTube/files", headers=alice_h).status_code == 403

        # Admin Home shelves include both YouTube and images stubs
        home = client.get("/api/v1/home", headers=admin_h).get_json()
        assert home["ok"] is True
        shelf_mods = {s["module"] for s in home["shelves"]}
        assert "YouTube" in shelf_mods
        assert "images" in shelf_mods

        # Server-side resized thumbnail (1200x800 -> max width 320) via ?api_key=
        thumb = client.get(f"/api/v1/media/thumb?path={paths['img_path']}&w=320&api_key={alice_tok}")
        assert thumb.status_code == 200
        assert thumb.mimetype == "image/jpeg"
        with Image.open(io.BytesIO(thumb.data)) as im:
            assert im.width == 320
            assert im.height <= 320

        # Alice is blocked from private folder thumbnail, stream, and rating
        assert client.get(f"/api/v1/media/thumb?path={paths['secret_img']}&w=320&api_key={alice_tok}").status_code == 403
        assert client.get(f"/api/v1/media/stream?path={paths['secret_img']}&api_key={alice_tok}").status_code == 403
        assert client.post("/api/v1/media/rate", headers=alice_h, json={
            "module": "images", "file_path": paths["secret_img"], "rating": 5,
        }).status_code == 403

        # Direct Range streaming (206 Partial Content) works with ?api_key=
        rng = client.get(
            f"/api/v1/media/stream?path={paths['video_path']}&api_key={alice_tok}",
            headers={"Range": "bytes=0-99"},
        )
        assert rng.status_code == 206
        assert len(rng.data) == 100

        # Read-only markdown content endpoint works for granted text folder
        txt = client.get(f"/api/v1/media/content?module=text&path={paths['note_path']}", headers=alice_h)
        assert txt.status_code == 200
        tdata = txt.get_json()
        assert tdata["is_markdown"] is True
        assert "Hello TV" in tdata["content"]

    def test_tv_web_browser_routes_served(self, tmp_path):
        app, _ = _build_api_test_app(tmp_path)
        client = app.test_client()

        redir = client.get("/tv", follow_redirects=False)
        assert redir.status_code == 302
        assert redir.headers["Location"].endswith("/tv/")

        idx = client.get("/tv/")
        assert idx.status_code == 200
        assert "Anagnorisis TV" in idx.get_data(as_text=True)

        js = client.get("/tv/js/app.js")
        assert js.status_code == 200

        # Dotfiles inside /tv/ are blocked
        assert client.get("/tv/.hidden").status_code == 403

    def test_canonical_module_ordering_declarative_schemas_and_clean_modules_tree(self, tmp_path):
        """Modules must be ordered: Files -> Images -> Music -> Text -> Videos -> External
        (plus Train at the end for web), expose full declarative UI schemas, and ship zero
        HTML/JS/CSS files inside modules/.
        """
        from pathlib import Path
        app, _ = _build_api_test_app(tmp_path)
        client = app.test_client()

        admin_tok = client.post("/api/v1/auth/login", json={
            "username": "alex", "password": "admin-password-123",
        }).get_json()["token"]
        h = {"Authorization": f"Bearer {admin_tok}"}

        # 1. TV/consumption order: Files -> Images -> Music -> Text -> Videos -> External
        tv_mods = client.get("/api/v1/modules?client=tv", headers=h).get_json()["modules"]
        assert [m["name"] for m in tv_mods] == [
            "files", "images", "music", "text", "videos", "WebSearch", "YouTube",
        ]

        # 2. Web order appends tool modules (train) after external modules
        web_mods = client.get("/api/v1/modules?client=web", headers=h).get_json()["modules"]
        assert [m["name"] for m in web_mods] == [
            "files", "images", "music", "text", "videos", "WebSearch", "YouTube", "train",
        ]

        # 3. Individual schema endpoint returns structural elements (no HTML/JS)
        files_schema = client.get("/api/v1/modules/files/schema", headers=h).get_json()["schema"]
        assert files_schema["page_type"] == "media_browser"
        assert files_schema["viewer"]["kind"] == "external_open"
        assert any(a["id"] == "manage_remote_servers" for a in files_schema["sidebar"]["actions"])
        assert any(f["id"] == "media_type" for f in files_schema["search"]["filters"])

        train_schema = client.get("/api/v1/modules/train/schema", headers=h).get_json()["schema"]
        assert train_schema["page_type"] == "training_dashboard"
        assert train_schema["clients"] == ["web"]

        # 4. Desktop webapp routes under /webapp/js/ and unified v0.2 icons are served
        assert client.get("/webapp/js/schema_renderer.js", headers=h).status_code == 200
        assert client.get("/webapp/js/.secret", headers=h).status_code == 403
        assert client.get("/static/icons/icon-512.png").status_code == 200
        assert client.get("/tv/vendor/icon-512.png").status_code == 200

        # 5. Zero HTML/JS/CSS files remain in modules/ (all UI moved to clients/webapp/)
        repo_root = Path(__file__).resolve().parent.parent
        leftover_ui = [
            str(p.relative_to(repo_root))
            for p in (repo_root / "modules").rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".css"}
        ]
        assert leftover_ui == [], f"Leftover UI files inside modules/: {leftover_ui}"

    def test_mcp_client_draft_jsonrpc_protocol_and_tools(self):
        """Verify the draft MCP client in clients/mcp/server.py speaks valid MCP
        JSON-RPC 2.0 and delegates tools cleanly to /api/v1/*.
        """
        import importlib.util
        import json
        from pathlib import Path

        mcp_path = Path(__file__).resolve().parent.parent / "clients" / "mcp" / "server.py"
        spec = importlib.util.spec_from_file_location("anagnorisis_mcp_server", mcp_path)
        mcp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mcp)

        calls = []

        class _FakeClient:
            token = "test-bearer-token"
            server_url = "http://anagnorisis.local:5001"

            def request(self, method, path, *, params=None, body=None, auth=True):
                calls.append((method, path, params, body))
                if path == "/api/v1/modules":
                    return {"ok": True, "ready": True, "modules": [{"name": "files", "title": "Files"}]}
                if path == "/api/v1/media/rate":
                    return {"ok": True, "file_path": body["file_path"], "rating": body["rating"]}
                return {"ok": True}

        fake = _FakeClient()

        init_resp = mcp.handle_jsonrpc_message(fake, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp["result"]["serverInfo"]["name"] == "anagnorisis-mcp"

        tools_resp = mcp.handle_jsonrpc_message(fake, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {"anagnorisis_list_modules", "anagnorisis_home_recommendations", "anagnorisis_search", "anagnorisis_rate_item"} <= tool_names

        list_resp = mcp.handle_jsonrpc_message(fake, {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "anagnorisis_list_modules", "arguments": {}},
        })
        assert list_resp["result"]["isError"] is False
        parsed = json.loads(list_resp["result"]["content"][0]["text"])
        assert parsed["modules"][0]["name"] == "files"

        rate_resp = mcp.handle_jsonrpc_message(fake, {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "anagnorisis_rate_item",
                "arguments": {"file_path": "osfs:///mnt/media/music/song.mp3", "rating": 9},
            },
        })
        assert rate_resp["result"]["isError"] is False
        assert calls[-1][1] == "/api/v1/media/rate"
        assert calls[-1][3] == {"file_path": "osfs:///mnt/media/music/song.mp3", "rating": 9}
