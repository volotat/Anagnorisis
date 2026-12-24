import os
from pathlib import Path
from anagnorisis_core.search.content_search import get_content_search
from src.socket_events import CommonSocketEvents
from src.file_manager import FileManager 
from anagnorisis_core.search.common_filters import CommonFilters
from anagnorisis_core.search.metadata_search import get_metadata_search

import modules.text.db_models as db_models
from anagnorisis_core.models.universal_evaluator import UniversalEvaluator

from src.module_helpers import make_scheduled_embedding_check, make_scheduled_rating_check
from src.scheduler import Scheduler
from omegaconf import OmegaConf
import src.db_models as main_db_models
import fs
import anagnorisis_core.storage.virtual_file_system as vfs

from flask import request
from anagnorisis_core.storage.file_paths import PathTraversalError
from src.app_factory.security_manager import SecurityManager
from src.user_context import get_current_user, get_current_user_id, get_user_paths
from src.utils import SortingProgressCallback, EmbeddingGatheringCallback

SUPPORTS_MULTI_USER = True

# -------------------------------------------------------------------------
# MODULE-SPECIFIC HELPER FUNCTIONS
# -------------------------------------------------------------------------

def get_text_preview(file_path):
    base_url, path_in_fs = vfs.resolve_base_and_path_from_url(file_path)

    preview_text = '' # Default no preview
    try:
        with fs.open_fs(base_url) as my_fs:
            with my_fs.open(path_in_fs, 'rb') as f:
                # Read at most 4 KiB — more than enough for 25 lines / 400 chars
                content_bytes = f.read(4096)
                content = content_bytes.decode('utf-8', errors='ignore')
                preview_text = '\n'.join(content.splitlines()[:25])
                if len(preview_text) > 400:
                    preview_text = preview_text[:400] + '...'
    except Exception as e:
        print(f"[TextModuleServer] Error reading preview from {file_path}: {e}")
        preview_text = 'Error loading preview!'

    return preview_text

class TextModuleServer:
    """
    Class-Based Module Controller for the 'Text' extension.
    """
    
    def __init__(self, app, socketio, cfg, app_root_folder):
        # 1. Store core dependencies
        self.app = app
        self.socketio = socketio
        self.cfg = cfg
        self.app_root_folder = app_root_folder
        self.cse = CommonSocketEvents(socketio, module_name="text")
        self.media_directory = cfg.text.media_directory

        if self.media_directory is None:
            raise ValueError("[TextModuleServer] Text media folder is not set.")

    def initialize(self):
        """Main lifecycle hook to boot up the module."""

        # One shared multimodal embedder backs every media type; this engine just
        # scopes it to 'text' files.
        self.cse.show_loading_status('Initializing text search engine...')
        self.text_search_engine = get_content_search(self.cfg, 'text')

        self.cse.show_loading_status('Loading the embedding model...')
        self.text_search_engine.initiate(models_folder=self.cfg.main.embedding_models_path)

        self.cse.show_loading_status('Initializing universal evaluator for text module...')
        self.text_evaluator = UniversalEvaluator()

        self.cse.show_loading_status('Setting up file manager...')
        self.file_manager = FileManager(
            app=self.app,
            cfg=self.cfg,
            media_directory=self.media_directory,
            engine=self.text_search_engine,
            module_name="text",
            media_formats=self.cfg.text.media_formats,
            socketio=self.socketio,
            db_schema=main_db_models.FilesLibrary,
        )

        # Metadata search is one process-wide, module-independent instance; it
        # resolves each file's media type (and with it the tag vocabulary and
        # embedding proxy) from its extension.
        self.cse.show_loading_status('Initializing metadata search...')
        self.metadata_search_engine = get_metadata_search(self.cfg)

        # Create common filters instance
        self.cse.show_loading_status('Setting up filters...')
        self.common_filters = CommonFilters(
            engine=self.text_search_engine,
            metadata_engine=self.metadata_search_engine,
            common_socket_events=self.cse,
            media_directory=self.media_directory,
            db_schema=main_db_models.FilesLibrary,
            user_id_provider=get_current_user_id,
        )


        # Bind all Socket.IO events to their respective class methods
        self.cse.show_loading_status('Registering socket events...')
        self._register_socket_events()
        self._register_schedulers()
        self._register_background_tasks()
        
        self.cse.show_loading_status('Text module ready!')

    def _register_socket_events(self):
        """Maps Socket.IO event strings directly to class methods."""
        # Note: on_event is much cleaner than using nested @socketio.on decorators
        self.socketio.on_event('emit_text_page_get_folders', self.handle_get_folders)
        self.socketio.on_event('emit_text_page_get_files', self.handle_get_files)
        self.socketio.on_event('emit_text_page_get_file_content', self.handle_open_file)
        self.socketio.on_event('emit_text_page_save_file_content', self.handle_save_file)

    def _register_schedulers(self):
        """Registers background tasks for the module."""
       
        app = self.app
        cfg = self.cfg

        # Proactively compute content embeddings for files not yet in the cache.
        # Without this nothing ever writes them, and every content search over
        # text would return no results at all.
        _check_and_submit_embedding = make_scheduled_embedding_check(
            app, 'Text', self.file_manager, self.text_search_engine, cfg, 'text'
        )
        Scheduler(
            app,
            interval_minutes=OmegaConf.select(
                cfg, 'text.embedding_update_interval_minutes', default=10),
            fn=_check_and_submit_embedding,
            name='Text: compute missing embeddings',
        )

        rating_update_interval = OmegaConf.select(cfg, 'text.rating_update_interval_minutes', default=None)
        _check_and_submit_rating = make_scheduled_rating_check(
            app, 'Text', self.file_manager, self.text_evaluator, cfg, 'text',
            self.update_model_ratings,
        )
        Scheduler(
            app,
            interval_minutes=rating_update_interval,
            fn=_check_and_submit_rating,
            name='Text: rate unrated files',
        )

        # TODO: Schedule to extract embeddings from files for semantic search to work
    
    def _register_background_tasks(self):
        """Registers background tasks for the module."""

        # Task that takes data (old user ratings needs to be preserved)from the old TextLibrary table and for each rated file create appropriate entry in new FilesLibrary table with the same user rating. This is a one-time migration task.

        def _check_if_migration_needed():
            # Check if there are any entries in the old TextLibrary table with user ratings
            # and these files do not exists or are not rated in the new FilesLibrary table.
            try:
                old_entries = db_models.TextLibrary.query.filter(
                    db_models.TextLibrary.user_rating.isnot(None)
                ).all()
            except Exception as exc:
                print(f"[TextModuleServer] DB query failed: {exc}")
                return False
            
            for old_entry in old_entries:
                new_path = fs.path.join(self.cfg.text.media_directory, old_entry.file_path)
                new_entry = main_db_models.FilesLibrary.query.filter_by(file_path=new_path).first()
                if not new_entry or new_entry.user_rating is None:
                    return True  # Migration needed for at least one file

        def _copy_ratings_from_old_table(ctx):
            """Task: Copy user ratings from the old TextLibrary table to the new FilesLibrary table."""
            try:
                old_entries = db_models.TextLibrary.query.filter(
                    db_models.TextLibrary.user_rating.isnot(None)
                ).all()
            except Exception as exc:
                print(f"[TextModuleServer] DB query failed: {exc}")
                return

            total = len(old_entries)
            if total == 0:
                print("[TextModuleServer] No user-rated text files found in old table.")
                return

            print(f"[TextModuleServer] {total} user-rated text files found in old table.")
            for i, old_entry in enumerate(old_entries):
                ctx.check()
                ctx.update((i + 1) / total, f'Copying rating for {i + 1}/{total}: {old_entry.file_path}')

                new_path = vfs.join_fs_url(self.cfg.text.media_directory, old_entry.file_path)
                
                # Check if the file already exists in the new table
                new_entry = main_db_models.FilesLibrary.query.filter_by(file_path=new_path).first()
                if new_entry:
                    # If user rating exists, ignore it; otherwise, update the existing entry
                    if new_entry.user_rating is None:
                        new_entry.user_rating = old_entry.user_rating
                        new_entry.user_rating_date = old_entry.user_rating_date
                else:
                    new_entry = main_db_models.FilesLibrary(
                        file_path=new_path,
                        user_rating=old_entry.user_rating,
                        user_rating_date=old_entry.user_rating_date
                    )
                    main_db_models.db.session.add(new_entry)

            # Commit all changes at once
            main_db_models.db.session.commit()
            print("[TextModuleServer] User ratings copied successfully.")

        if _check_if_migration_needed():
            self.app.task_manager.submit('TextModuleServer: Copy ratings from old table', _copy_ratings_from_old_table)


    def update_model_ratings_schedule(self):
        # TODO:
        # Instead of updating all the files in the text media directory, we want to build a list of files we encounter (both locally and remotely) and
        # store them in some list with the priority score, and the more time we encounter a file, the more priority it gets to be rated and described. 
        # This way we can focus on the most relevant files first.

        print('[TextModuleServer] update_model_ratings_schedule')

        if self.text_evaluator.hash is None:
            return
        candidates = self.file_manager.get_unrated_files(self.text_evaluator.hash)
        total = len(candidates)
        batch_size = self.cfg.text.rating_update_batch_size
        batch_size = min(batch_size, total) if batch_size else total
        count_str = f"{batch_size} of {total}" if batch_size < total else f"{total}"
        print(f"[TextModuleServer] Rating {count_str} files...")

        def task(ctx):    
            files_list = candidates[:batch_size]
            ctx.update(0.0, f'Rating {len(files_list)} of {total} files...')
            self.update_model_ratings(files_list, ctx=ctx)

        return self.app.task_manager.submit(f'[TextModuleServer] rate unrated files: ({count_str})', task)

    def update_model_ratings(self, files_list, ctx=None, *, user_id=None, model_path=None):
        print(f'[TextModuleServer] update_model_ratings (user_id={user_id})')

        _progress = [0.0]

        def _status(msg):
            if ctx is not None:
                ctx.update(_progress[0], msg)
            else:
                self.cse.show_search_status(msg)

        def _check_if_paused():
            if ctx is not None:
                ctx.check()

        if user_id is None:
            user_id = get_current_user_id()
        if user_id is None:
            return
        if model_path:
            model_hash = self.text_evaluator.load_if_exists(model_path)
        else:
            model_hash = self.text_evaluator.hash
        if model_hash is None:
            print('[TextModuleServer] Universal evaluator not trained yet. Skipping model rating update.')
            return

        _embedding_callback = EmbeddingGatheringCallback(_status)

        # Choose embedding strategy from config (mirrors universal training)
        text_embed_method = OmegaConf.select(self.cfg, "evaluator.text_embedding_method", default="full_text")
        if text_embed_method == "full_text":
            # Full chunked content via TextSearch cache — consistent with universal training
            embeddings = self.text_search_engine.process_files(
                files_list, callback=_embedding_callback, media_folder=self.media_directory
            )
        else:
            # Metadata/summary description path — one description per file
            embeddings = []
            for ind, file_path in enumerate(files_list):
                _check_if_paused()
                _progress[0] = (ind + 1) / len(files_list) * 0.7
                description = self.metadata_search_engine.generate_full_description(
                    file_path,
                    generate_desc_if_not_in_cache=False,
                )
                self.metadata_search_engine.omni_descriptor.unload()
                if description and len(description.strip()) >= 10:
                    chunk_embs = self.metadata_search_engine.embedder.embed_text(description)
                    embeddings.append(chunk_embs if chunk_embs is not None else [])
                else:
                    embeddings.append([])

        model_ratings = self.text_evaluator.predict(embeddings)

        # Update the model ratings in the database
        _progress[0] = 0.7
        _status(f"Updating model ratings of files...")
        new_items = []
        update_items = []
        last_shown_time = 0
        for ind, full_path in enumerate(files_list):
            _check_if_paused()
            model_rating = model_ratings[ind].item()

            db_item = main_db_models.FilesLibrary.query.filter_by(
                user_id=user_id, file_path=full_path
            ).first()
            if db_item:
                db_item.model_rating = model_rating
                db_item.model_hash = model_hash
                update_items.append(db_item)
            else:
                file_data = {
                    "user_id": user_id,
                    # "hash": hash,
                    # "hash_algorithm": self.text_search_engine.get_hash_algorithm(),
                    "file_path": full_path,
                    "model_rating": model_rating,
                    "model_hash": model_hash
                }
                new_items.append(main_db_models.FilesLibrary(**file_data))

            _progress[0] = 0.7 + (ind + 1) / len(files_list) * 0.3
            _status(f"Updated model ratings for {ind+1}/{len(files_list)} files.")

        # Bulk update and insert
        if update_items:
            main_db_models.db.session.bulk_save_objects(update_items)
        if new_items:
            main_db_models.db.session.bulk_save_objects(new_items)

        # Commit the transaction
        db_models.db.session.commit()

    # -------------------------------------------------------------------------
    # SOCKET EVENT HANDLERS
    # -------------------------------------------------------------------------

    def handle_get_folders(self, data):
        """Returns a list of folders in the specified path."""
        path = data.get('path', '')
        return self.file_manager.get_folders(path)

    def handle_get_files(self, data):
        """Scans the requested path and returns module-related files."""
        # Define available filters
        filters = {
            # "by_file": filter_by_file, # special sorting case when file path used as query
            "by_text": self.common_filters.filter_by_text, # special sorting case when text used as query, i.e. all other cases wasn't triggered
            "file_size": self.common_filters.filter_by_file_size,
            # "length": self.common_filters.filter_by_length,
            # "similarity": self.common_filters.filter_by_similarity, 
            # "random": self.common_filters.filter_by_random, 
            "rating": self.common_filters.filter_by_rating,
            # "recommendation": filter_by_recommendation
        }

        current_user = get_current_user()
        current_uid = getattr(current_user, 'id', None)
        user_model_hash = (
            self.text_evaluator.get_model_hash_for_path(
                get_user_paths(current_user, app=self.app).evaluator_model_path
            )
            if current_user is not None and not getattr(current_user, 'is_ephemeral', False)
            else None
        )

        # Define a method to gather domain specific file information
        def get_file_info(full_path):
            db_item = (
                main_db_models.FilesLibrary.query.filter_by(
                    user_id=current_uid, file_path=full_path
                ).first()
                if current_uid is not None
                else None
            )
                    
            user_rating = None
            model_rating = None
            rating_is_stale = None
            file_data = None

            if db_item:
                user_rating = db_item.user_rating
                model_rating = db_item.model_rating
                rating_is_stale = (
                    db_item.model_rating is not None
                    and user_model_hash is not None
                    and db_item.model_hash != user_model_hash
                )
                file_data = self.text_search_engine.get_metadata(full_path)  
            else:
                print(f"[TextModule:Serve] File '{full_path}' not found in the database.")

            preview = get_text_preview(full_path)
            return {
                    "user_rating": user_rating,
                    "model_rating": model_rating,
                    "rating_is_stale": rating_is_stale,
                    "preview_text": preview,    
                    "file_data": file_data,
                }

        _allowed = {'path', 'pagination', 'limit', 'text_query', 'seed', 'mode', 'order', 'temperature'}
        input_params = {k: v for k, v in (data or {}).items() if k in _allowed}
        input_params.update({
            "filters": filters,
            "get_file_info": get_file_info,
        })
        return self.file_manager.get_files(**input_params)

    def handle_open_file(self, data):
        """Reads the content of a text file and sends it back to the frontend."""

        file_path = (data or {}).get('file_path')
        sid = getattr(request, 'sid', None)

        try:
            authz = SecurityManager.authorize_path(self.app, file_path)
        except PathTraversalError as exc:
            print(f"[Security][TextModuleServer] Blocked unauthorized file read: {exc}")
            self.socketio.emit(
                'emit_text_page_show_file_content',
                {"content": "Access denied.", "file_path": file_path, "error": "Forbidden"},
                room=sid,
            )
            return {"error": "Forbidden"}

        try:
            with fs.open_fs(authz.base_url) as my_fs:
                # Read as binary and decode manually
                with my_fs.open(authz.path_in_fs, 'rb') as f:
                    content_bytes = f.read()
                    content = content_bytes.decode('utf-8', errors='ignore')
            self.socketio.emit(
                'emit_text_page_show_file_content',
                {"content": content, "file_path": file_path},
                room=sid,
            )
        except Exception as e:
            print(f"[TextModuleServer] Error reading file: {authz.normalized_url}: {e}")
            self.socketio.emit(
                'emit_text_page_show_file_content',
                {"content": "Error loading file.", "file_path": file_path},
                room=sid,
            )

    def handle_save_file(self, data):
        """Saves the content of a text file sent from the frontend (Admin-only)."""
        user = get_current_user()
        if user is None or not getattr(user, 'can_write_files', False):
            print("[Security][TextModuleServer] Blocked non-admin text file write attempt")
            return {"error": "Forbidden: read-only users cannot edit files"}

        file_path = (data or {}).get('file_path')
        text_content = (data or {}).get('text_content')
        if not isinstance(text_content, str):
            return {"error": "Invalid text content"}

        allowed_suffixes = tuple(self.cfg.text.media_formats) + ('.meta',)
        try:
            authz = SecurityManager.authorize_path(
                self.app,
                file_path,
                require_local=True,
                allowed_suffixes=allowed_suffixes,
            )
        except PathTraversalError as exc:
            print(f"[Security][TextModuleServer] Blocked unauthorized file write: {exc}")
            return {"error": "Forbidden"}

        try:
            with fs.open_fs(authz.base_url) as my_fs:
                # Open as binary 'wb' to write encoded text bytes safely
                with my_fs.open(authz.path_in_fs, 'wb') as f:
                    f.write(text_content.encode('utf-8'))
            print(f"[TextModuleServer] File saved: {authz.normalized_url}")
            return {"ok": True}
        except Exception as e:
            print(f"[TextModuleServer] Error saving file: {authz.normalized_url}: {e}")
            return {"error": "Failed to save file"}


# -------------------------------------------------------------------------
# MODULE FACTORY ENTRY POINT
# -------------------------------------------------------------------------
def register_module(app, socketio, cfg, data_folder):
    """
    Standardized entry point called by the ExtensionManager.
    It instantiates the controller and boots it up.
    """
    module_server = TextModuleServer(app, socketio, cfg, data_folder)
    module_server.initialize()
    return module_server