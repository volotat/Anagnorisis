import os
from flask import Flask, send_from_directory
from flask_socketio import SocketIO
from jinja2 import ChoiceLoader, FileSystemLoader
from werkzeug.exceptions import NotFound

# Import our dedicated managers
from .config_manager import ConfigManager
from .database_manager import DatabaseManager
from .security_manager import SecurityManager
from .auth_routes import register_auth_routes
from .admin_routes import register_admin_routes
from .route_manager import RouteManager
from .extension_manager import ExtensionManager
from .watchdog_manager import WatchdogManager
from .event_manager import EventManager
from src.api_v1 import register_api_v1
from src.user_manager import has_any_users

class _AnagnorisisFlask(Flask):
    """Flask subclass serving webapp static assets from ``clients/webapp/static/``
    first, falling back to repo-level ``static/`` for wiki documentation images.
    """

    def send_static_file(self, filename):
        try:
            return super().send_static_file(filename)
        except NotFound:
            root_folder = getattr(self, 'root_folder', None)
            if root_folder:
                legacy_static = os.path.join(root_folder, 'static')
                if os.path.isdir(legacy_static):
                    return send_from_directory(legacy_static, filename)
            raise


def create_app(root_folder):
    """
    APPLICATION FACTORY PATTERN
    This function coordinates the initialization of the entire Anagnorisis application.
    """

    # # -------------------------------------------------------------------
    # # ML WARM-UP / THREADING FIX
    # # Hugging Face 'transformers' uses a custom lazy-loading module that is 
    # # NOT thread-safe. We must pre-warm it heavily on the main thread here 
    # # so it gets securely cached in sys.modules before background tasks start.
    # print("Pre-warming ML libraries to ensure thread-safety...")
    # try:
    #     import transformers
    #     from transformers import AutoConfig
    #     import src.base_search_engine
    # except ImportError as e:
    #     print(f"Warning during ML warm-up: {e}")
    # # -------------------------------------------------------------------

    # 1. Base Setup: Load Configuration & Paths
    cfg, user_cfg, paths = ConfigManager.setup(root_folder)

    # 2. Initialize Flask App & SocketIO
    # The desktop web client lives completely under clients/webapp/ (templates + static + js).
    # We keep a secondary Jinja FileSystemLoader on modules/ strictly as a legacy fallback
    # for third-party modules that have not yet migrated to declarative UI schemas.
    app = _AnagnorisisFlask(
        __name__,
        template_folder='../../clients/webapp/templates',
        static_folder='../../clients/webapp/static',
    )
    legacy_modules_dir = os.path.join(root_folder, 'modules')
    if os.path.isdir(legacy_modules_dir):
        app.jinja_loader = ChoiceLoader([
            app.jinja_loader,
            FileSystemLoader(legacy_modules_dir),
        ])
    app.config['SECRET_KEY'] = SecurityManager.resolve_secret_key(
        cfg.main.get('flask_secret_key')
    )
    
    # Attach shared configuration securely to the app instance to prevent variable-passing.
    app.cfg = cfg
    app.user_cfg = user_cfg
    app.paths = paths
    app.root_folder = root_folder

    # Default cors_allowed_origins=None enforces strict same-origin matching in Engine.IO
    # (blocking Cross-Site WebSocket Hijacking). Override via ANAGNORISIS_CORS_ALLOWED_ORIGINS.
    socketio = SocketIO(
        app,
        cors_allowed_origins=SecurityManager.get_cors_allowed_origins(),
        manage_session=False,
        path="/socket.io",
    )

    # 3. Initialize Sub-Systems (Strict execution order is maintained here)
    # Each manager binds its specific logic exclusively via the app instance.
    SecurityManager.init_app(app, socketio)
    DatabaseManager.init_app(app)
    ExtensionManager.init_models(app) # Must happen before db creation!
    DatabaseManager.create_and_migrate(app)
    register_auth_routes(app)
    register_admin_routes(app)
    register_api_v1(app)
    RouteManager.init_app(app)
    ExtensionManager.init_socket_events(app, socketio)
    WatchdogManager.init_watchdog(app, socketio)
    EventManager.init_socket_events(app, socketio)

    # 4. Memory system — owns the embedding/omni models directly and writes
    #    durable memory .md files when files are rated. Built after
    #    init_socket_events so app.task_manager exists (save_memory enqueues
    #    background tasks through it).
    from src.memory_system import MemorySystem
    app.memory_system = MemorySystem(
        cfg=cfg,
        cache_path=cfg.main.cache_path,
        memory_path=cfg.main.memory_path,
        models_folder=cfg.main.embedding_models_path,
        personal_models_path=cfg.main.personal_models_path,
        task_manager=app.task_manager,
        app=app,
    )
    # One-time migration: convert any DB-only ratings into memory files.
    # On an existing instance upgrading to multi-user (no users yet), defer
    # this until first-user /setup completes and adopts legacy memory/models
    # into project_config/users/<admin_username>/ (adopt_legacy_data submits it).
    with app.app_context():
        if has_any_users():
            app.task_manager.submit(
                'Migrate DB ratings to memory', app.memory_system.migrate_db_ratings_to_memory
            )

    # 5. Metadata indexer — the two universal background passes that fill the
    #    description and metadata-embedding caches for every file on every
    #    configured server. Module-independent, so it lives here rather than in
    #    any module's serve.py. Built after init_socket_events so app.task_manager
    #    exists for Scheduler to register itself in the Task Manager UI.
    from src.metadata_indexer import MetadataIndexer
    app.metadata_indexer = MetadataIndexer(app, cfg)

    return app, socketio, cfg
