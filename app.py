import os
import multiprocessing
from omegaconf import OmegaConf
from src.app_factory import create_app

# Define the absolute root of the project ONCE at the top level.
# This is safe for child processes to read.
ROOT_FOLDER = os.path.dirname(os.path.abspath(__file__))


def _ensure_spawn_start_method():
    """Enforce 'spawn' multiprocessing so PyTorch and CUDA never deadlock in child workers."""
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass


def create_wsgi_app():
    """WSGI application factory for Gunicorn and other production WSGI servers.

    Called inside the single Gunicorn worker process *after* fork
    (``preload_app=False``) so PyTorch/CUDA, SQLite connections, background
    threads, and 'spawn' multiprocessing are never initialized before fork.
    """
    _ensure_spawn_start_method()
    app, _socketio, _cfg = create_app(ROOT_FOLDER)
    return app


def _read_bind_address():
    """Read host and port from config.yaml without initializing the full app."""
    cfg_path = os.path.join(ROOT_FOLDER, 'config.yaml')
    host = '0.0.0.0'
    port = 5001
    if os.path.exists(cfg_path):
        raw = OmegaConf.load(cfg_path)
        host = str(OmegaConf.select(raw, 'main.host', default=host) or host)
        port = int(OmegaConf.select(raw, 'main.port', default=port) or port)
    return host, port


def _run_with_gunicorn(host: str, port: int):
    """Serve the app with Gunicorn's threaded worker (gthread).

    Why 1 worker + gthread + simple-websocket:
      * Real OS threads avoid eventlet/gevent monkey-patching issues with
        PyTorch/CUDA, sqlite3, ffmpeg subprocesses, and watchdog.
      * simple-websocket enables native WebSocket upgrades for Flask-SocketIO
        directly on Gunicorn's gthread worker.
      * A single worker process keeps GPU models, TaskManager, Scheduler, and
        Socket.IO rooms unified in memory.
    """
    from gunicorn.app.base import BaseApplication

    threads = int(os.environ.get('ANAGNORISIS_THREADS', '64') or '64')

    class _AnagnorisisGunicornApp(BaseApplication):
        def __init__(self, options):
            self.options = options
            super().__init__()

        def load_config(self):
            for key, value in self.options.items():
                if key in self.cfg.settings and value is not None:
                    self.cfg.set(key.lower(), value)

        def load(self):
            return create_wsgi_app()

    options = {
        'bind': f'{host}:{port}',
        'worker_class': 'gthread',
        'workers': 1,
        'threads': threads,
        # Disable arbiter worker-kill timeout: a single gthread worker handles
        # long-lived WebSocket/HLS streams and may run a large SQLite schema
        # upgrade on first boot; killing it mid-migration would be harmful.
        'timeout': 0,
        'graceful_timeout': 30,
        'keepalive': 5,
        # Must remain False so create_app() runs inside the worker after fork.
        'preload_app': False,
        # Keep Gunicorn startup/error logs visible in the container log without
        # flooding it with an access line for every thumbnail or HLS chunk.
        'errorlog': '-',
        'accesslog': None,
    }
    print(f"Starting Anagnorisis with Gunicorn (gthread, 1 worker, {threads} threads) on {host}:{port}...")
    _AnagnorisisGunicornApp(options).run()


if __name__ == '__main__':
    use_werkzeug = os.environ.get('ANAGNORISIS_USE_WERKZEUG', '').strip().lower() in ('1', 'true', 'yes')
    host, port = _read_bind_address()

    if not use_werkzeug:
        try:
            import gunicorn  # noqa: F401
        except ImportError:
            use_werkzeug = True
            print("[Server] Gunicorn is not available on this platform; falling back to Werkzeug.")

    if not use_werkzeug:
        _run_with_gunicorn(host, port)
    else:
        # Fallback for platforms where Gunicorn is unavailable (e.g. Windows)
        # or when ANAGNORISIS_USE_WERKZEUG=1 is explicitly requested.
        _ensure_spawn_start_method()
        app, socketio, cfg = create_app(ROOT_FOLDER)
        print(f"Starting the application with Werkzeug on {cfg.main.host}:{cfg.main.port}...")
        socketio.run(
            app,
            host=cfg.main.host,
            port=cfg.main.port,
            allow_unsafe_werkzeug=True,
        )
