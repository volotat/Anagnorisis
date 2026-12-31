import os
import time
import traceback
from importlib import import_module
from contextlib import contextmanager
from flask import abort, render_template
from src.db_models import db
from src.module_ui_schema import (
    discover_module_ui_schema,
    get_module_ui_schema,
    module_has_legacy_template,
    order_module_names,
)
from src.task_manager import TaskManager
from src.socket_events import CommonSocketEvents
from src.user_context import get_allowed_module_names, get_current_user

class ExtensionManager:
    """Manages dynamic discovery, DB model binding, and background initialization of app modules."""
    
    @classmethod
    def get_extension_names(cls, root_folder):
        """List all folders in the extensions directory"""
        modules_dir = os.path.join(root_folder, 'modules')
        if not os.path.exists(modules_dir):
            return []
        extension_names = [entry.name for entry in os.scandir(modules_dir) if entry.is_dir()]
        return [entry for entry in extension_names if not entry.startswith('_')]

    @classmethod
    def init_models(cls, app):
        """Dynamically binds module db_models to SQLAlchemy metadata."""
        extension_names = cls.get_extension_names(app.root_folder)
        
        # Import models from each extension
        for extension_name in extension_names:
            # Check if the extension has a db_models.py file
            if not os.path.exists(os.path.join(app.root_folder, 'modules', extension_name, 'db_models.py')):
                continue

            # Import the module
            module = import_module(f'modules.{extension_name}.db_models')

            # Get the attributes of the module
            for attr_name in dir(module):
                attr = getattr(module, attr_name)

                # If the attribute is a SQLAlchemy model, add it to the SQLAlchemy instance
                if isinstance(attr, db.Model):
                    db.Model.metadata.tables[attr.__tablename__] = attr.__table__

    @classmethod
    def init_socket_events(cls, app, socketio):
        """Initializes TaskManager, CSV imports, and async background module loading."""
        
        # Initialize the background task manager (queue + worker thread)
        task_manager = TaskManager(socketio, app)
        app.task_manager = task_manager

        @socketio.on('emit_import_database_csv')
        def import_database_csv(csv_data):
            """
            Handles the import of data from a CSV string into the database.
            Admin-only: mutates database rows across tables.
            """
            user = get_current_user()
            if user is None or not getattr(user, 'can_manage_db', False):
                print('[Security] Blocked non-admin CSV database import attempt')
                return {'error': 'Forbidden: admin permission required'}
            print('Importing the database from csv')
            from src.db_models import import_db_from_csv
            import_db_from_csv(db.session, csv_data)
            print('Database has been imported successfully')
            
        cls._register_extensions_async(app, socketio)

    @classmethod
    def _register_extensions_async(cls, app, socketio):
        """
        Registers routes immediately with a wrapper.
        Starts initialization in a SINGLE background thread to avoid import race conditions.
        """
        extension_names = order_module_names(cls.get_extension_names(app.root_folder), include_tools=True)
        app.extension_names = list(extension_names)
        if not hasattr(app, 'multi_user_modules'):
            app.multi_user_modules = set()
        app.extensions_initialized = False
        app.registered_modules = {}
        app.module_ui_schemas = {}
        MODULE_STATUS = {name: False for name in extension_names}

        # Filter valid extensions first & pre-load lightweight declarative UI schemas
        valid_extensions = []
        for extension_name in extension_names:
            if os.path.exists(os.path.join(app.root_folder, 'modules', extension_name, 'serve.py')):
                valid_extensions.append(extension_name)
                early_schema = discover_module_ui_schema(app.root_folder, extension_name)
                if early_schema is not None:
                    app.module_ui_schemas[extension_name] = early_schema

        # 1. Register wrappers for all valid extensions
        for extension_name in valid_extensions:
            # We bind extension_name as a default arg to capture it in the closure
            def view_wrapper(name=extension_name):
                user = get_current_user()
                if name not in get_allowed_module_names(app, user, extension_names):
                    abort(403)
                if not MODULE_STATUS.get(name, False):
                    return render_template('loading.html', module_name=name)
                else:
                    return cls._create_real_route(app, name, app.cfg, extension_names)()

            # Register the URL rule immediately
            app.add_url_rule(f'/{extension_name}', f'{extension_name}_route', view_wrapper)

        # 2. Define a sequential initialization function
        def sequential_initializer():
            print("Starting sequential initialization of extensions...")
            # Give the server a moment to fully start up
            time.sleep(1)
            for extension_name in valid_extensions:
                cls._background_init_extension(app, socketio, app.cfg, app.root_folder, extension_name, MODULE_STATUS)
            app.extensions_initialized = True
            print("All extensions initialized.")

        # 3. Start the SINGLE background task
        socketio.start_background_task(sequential_initializer)

    @staticmethod
    def _create_real_route(app, ext_name, cfg, extension_names):
        """Returns the actual extension route function.

        Schema-driven modules (the default for all modern modules) render
        ``clients/webapp/templates/module_page.html`` directly from their
        declarative UI schema. Unmigrated legacy third-party modules that ship
        a ``modules/<name>/page.html`` without declaring a schema continue to
        render cleanly through ``_module_wrapper.html``.
        """
        def extension_route():
            explicit_schema = get_module_ui_schema(app, ext_name, require_explicit=True)
            if explicit_schema is None and module_has_legacy_template(app.root_folder, ext_name):
                return render_template(
                    '_module_wrapper.html',
                    module_template=f'{ext_name}/page.html',
                    cfg=cfg,
                    pages=extension_names,
                    current_page=ext_name,
                )
            schema = explicit_schema or get_module_ui_schema(app, ext_name)
            return render_template(
                'module_page.html',
                module_schema=schema,
                cfg=cfg,
                pages=extension_names,
                current_page=ext_name,
            )
        return extension_route

    @staticmethod
    def _background_init_extension(app, socketio, cfg, data_folder, ext_name, MODULE_STATUS):
        """Initializes a single extension in the background."""
        print(f"[{ext_name}] Starting background initialization...")

        # Emit initial status
        socketio.emit('emit_loading_status', {
            'module': ext_name,
            'status': 'Starting initialization...'
        })
        
        serve_module_path = f'modules.{ext_name}.serve'
        try:
            # Use app_context for the import as well
            with app.app_context():
                socketio.emit('emit_loading_status', {
                    'module': ext_name,
                    'status': 'Loading module...'
                })
                
                module = import_module(serve_module_path)
                if getattr(module, 'SUPPORTS_MULTI_USER', False):
                    app.multi_user_modules.add(ext_name)

                # Capture declarative UI schema if declared directly on serve.py
                serve_schema = None
                if hasattr(module, 'get_ui_schema') and callable(module.get_ui_schema):
                    serve_schema = module.get_ui_schema()
                elif isinstance(getattr(module, 'UI_SCHEMA', None), dict):
                    serve_schema = module.UI_SCHEMA

                # This is the heavy blocking call.
                # We wrap it to allow it to register routes even though the app is running.
                with ExtensionManager._allow_route_modifications(app):
                    # NEW ARCHITECTURE: Look for the clean factory hook
                    if hasattr(module, 'register_module') and callable(module.register_module):
                        instance = module.register_module(app, socketio, cfg, data_folder)
                        if instance is not None:
                            app.registered_modules[ext_name] = instance
                            if serve_schema is None and hasattr(instance, 'get_ui_schema') and callable(instance.get_ui_schema):
                                serve_schema = instance.get_ui_schema()
                    
                    # OLD ARCHITECTURE: Fallback for legacy modules
                    elif hasattr(module, 'init_socket_events') and callable(module.init_socket_events):
                        module.init_socket_events(socketio, app=app, cfg=cfg, data_folder=data_folder)
                    
                    else:
                        print(f"[{ext_name}] Warning: No register_module or init_socket_events found.")

                if isinstance(serve_schema, dict):
                    app.module_ui_schemas[ext_name] = serve_schema
                
            print(f"[{ext_name}] Initialization complete.")
            MODULE_STATUS[ext_name] = True
            
            # Emit final status update (this gets stored in _GLOBAL_MODULE_STATUS)
            socketio.emit('emit_loading_status', {
                'module': ext_name,
                'status': 'Initialization complete'
            })
            
            # Notify any clients waiting on the loading screen
            socketio.emit(f'module_ready_{ext_name}', {'status': 'ready'})
            
        except Exception as e:
            print(f"[{ext_name}] Error initializing: {e}")
            traceback.print_exc()
            # Emit error to the loading screen so the user sees it
            socketio.emit('emit_show_search_status', f"Error initializing {ext_name}: {str(e)}")

    @staticmethod
    @contextmanager
    def _allow_route_modifications(app):
        """
        Context manager to temporarily allow route registration after the app has started.
        This bypasses Flask's safety check to allow background initialization of modules
        that contain @app.route decorators.
        """
        # We monkey-patch the internal check method to do nothing temporarily
        if hasattr(app, '_check_setup_finished'):
            original_check = app._check_setup_finished
            # Replace with a no-op lambda
            app._check_setup_finished = lambda *args, **kwargs: None
            try:
                yield
            finally:
                # Restore the original check
                app._check_setup_finished = original_check
        else:
            # Fallback for older Flask versions or if internal API changes
            yield