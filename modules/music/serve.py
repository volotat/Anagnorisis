import os
import datetime

import numpy as np
from flask import request
from omegaconf import OmegaConf

from anagnorisis_core.storage.file_paths import PathTraversalError
from src.app_factory.security_manager import SecurityManager
from src.user_context import get_current_user, get_current_user_id, get_user_paths

SUPPORTS_MULTI_USER = True

from anagnorisis_core.search.content_search import get_content_search
from src.socket_events import CommonSocketEvents
from src.file_manager import FileManager
from anagnorisis_core.search.common_filters import CommonFilters
from anagnorisis_core.search.metadata_search import get_metadata_search

import modules.music.db_models as db_models
from anagnorisis_core.models.universal_evaluator import UniversalEvaluator

import src.db_models as main_db_models
import anagnorisis_core.storage.virtual_file_system as vfs

from src.utils import convert_length, time_difference, SortingProgressCallback, EmbeddingGatheringCallback
from anagnorisis_core.search.recommendation_engine import sort_files_by_recommendation
from src.scheduler import Scheduler
import src.module_helpers

# -------------------------------------------------------------------------
# EVENTS
# -------------------------------------------------------------------------
# Incoming (handled via socketio.on_event):
#   emit_music_page_get_folders
#   emit_music_page_get_files
#   emit_music_page_get_song_details
#   emit_music_page_set_song_play_rate
#   emit_music_page_update_song_info
#   emit_music_page_song_start_playing
#   emit_music_page_get_path_to_media_folder
#   emit_music_page_update_path_to_media_folder
#   emit_music_page_open_file_in_folder
#
# Outgoing (emitted via socketio.emit):
#   emit_music_page_show_song_details
#   emit_music_page_show_path_to_media_folder
#   (status events are emitted automatically by CommonSocketEvents)
# -------------------------------------------------------------------------


class MusicModuleServer:
    """
    Class-Based Module Controller for the 'music' extension.

    Architecture mirrors modules/text/serve.py:
      * User / model ratings live in the shared FilesLibrary table (keyed by
        file_path) so they work with FileManager.get_unrated_files() and
        CommonFilters.filter_by_rating().
      * Play-tracking data (full_play_count / skip_count / last_played) lives
        in the module-specific MusicLibrary table, joined by file_path.
      * All file I/O is VFS / remote-server aware.
    """

    def __init__(self, app, socketio, cfg, app_root_folder):
        # 1. Store core dependencies
        self.app = app
        self.socketio = socketio
        self.cfg = cfg
        self.app_root_folder = app_root_folder
        self.cse = CommonSocketEvents(socketio, module_name="music")
        self.media_directory = cfg.music.media_directory

        if self.media_directory is None:
            raise ValueError("[MusicModuleServer] Music media folder is not set.")

    def initialize(self):
        """Main lifecycle hook to boot up the module."""

        # One shared multimodal embedder backs every media type; this engine just
        # scopes it to 'audio' files.
        self.cse.show_loading_status('Initializing music search engine...')
        self.music_search_engine = get_content_search(self.cfg, 'audio')

        self.cse.show_loading_status('Loading the embedding model...')
        self.music_search_engine.initiate(models_folder=self.cfg.main.embedding_models_path)

        self.cse.show_loading_status('Initializing universal evaluator for music module...')
        self.music_evaluator = UniversalEvaluator()

        self.cse.show_loading_status('Setting up file manager...')
        self.file_manager = FileManager(
            app=self.app,
            cfg=self.cfg,
            media_directory=self.media_directory,
            engine=self.music_search_engine,
            module_name="music",
            media_formats=self.cfg.music.media_formats,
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
            engine=self.music_search_engine,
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

        self.cse.show_loading_status('Music module ready!')

    def _register_socket_events(self):
        """Maps Socket.IO event strings directly to class methods."""
        self.socketio.on_event('emit_music_page_get_folders', self.handle_get_folders)
        self.socketio.on_event('emit_music_page_get_files', self.handle_get_files)
        self.socketio.on_event('emit_music_page_get_song_details', self.handle_get_song_details)
        self.socketio.on_event('emit_music_page_set_song_play_rate', self.handle_set_play_rate)
        self.socketio.on_event('emit_music_page_song_start_playing', self.handle_song_start_playing)
        self.socketio.on_event('emit_music_page_get_path_to_media_folder', self.handle_get_path_to_media_folder)
        self.socketio.on_event('emit_music_page_update_path_to_media_folder', self.handle_update_path_to_media_folder)
        self.socketio.on_event('emit_music_page_open_file_in_folder', self.handle_open_file_in_folder)

        # .meta sidecar handlers + full description handler (shared helper)
        src.module_helpers.register_meta_handlers(
            self.socketio, 'music', self.metadata_search_engine
        )

    def _register_schedulers(self):
        """Registers background schedulers for the module."""
        app = self.app
        cfg = self.cfg

        # Proactively compute embeddings for any files not yet in the cache.
        _check_and_submit_embedding = src.module_helpers.make_scheduled_embedding_check(
            app, 'Music', self.file_manager, self.music_search_engine, cfg, 'music'
        )
        embedding_update_interval = OmegaConf.select(
            cfg, 'music.embedding_update_interval_minutes', default=10
        )
        Scheduler(
            app,
            interval_minutes=embedding_update_interval,
            fn=_check_and_submit_embedding,
            name='Music: compute missing embeddings',
        )

        # Proactively rate unrated files using the shared factory (writes to FilesLibrary)
        _check_and_submit_rating = src.module_helpers.make_scheduled_rating_check(
            app, 'Music', self.file_manager, self.music_evaluator, cfg, 'music',
            self.update_model_ratings,
        )
        rating_update_interval = OmegaConf.select(cfg, 'music.rating_update_interval_minutes', default=None)
        Scheduler(
            app,
            interval_minutes=rating_update_interval,
            fn=_check_and_submit_rating,
            name='Music: rate unrated files',
        )

        # Descriptions and metadata embeddings are filled by the app-wide
        # MetadataIndexer (src/metadata/indexer.py), which covers every media
        # type on every server in one pass.

    def _register_background_tasks(self):
        """One-time migration task.

        Previously user/model ratings for music were stored in MusicLibrary using
        RELATIVE file paths (e.g. 'Artist/Album/track.mp3'). The new system keys
        everything by full VFS URLs in the shared FilesLibrary table. This task:

          1. Normalizes every MusicLibrary.file_path to a full VFS URL (prepends
             the music media directory) — committing that fix first so MusicLibrary
             itself becomes consistent with the new path scheme.
          2. Copies user/model ratings from MusicLibrary into FilesLibrary, keyed
             by the now-normalized file_path.

        It is a no-op once everything has been migrated (paths already absolute,
        and ratings already present in FilesLibrary).
        """

        def _normalize_path(raw_path):
            """Convert a legacy relative path into a full VFS URL.

            Legacy rows stored paths relative to the music media directory
            (e.g. 'Artist/Album/track.mp3'); new code expects full VFS URLs
            (e.g. 'osfs:///mnt/media/music/Artist/Album/track.mp3'). If the path
            already contains '://' it is already a VFS URL and is returned as-is.
            """
            if not raw_path:
                return raw_path
            if '://' in raw_path:
                return raw_path
            # Prepend the configured music media directory.
            return vfs.join_fs_url(self.media_directory, raw_path)

        def _normalize_old_paths(ctx):
            """Pass 1: rewrite MusicLibrary.file_path values to full VFS URLs."""
            try:
                candidates = db_models.MusicLibrary.query.filter(
                    db_models.MusicLibrary.file_path.isnot(None)
                ).all()
            except Exception as exc:
                print(f"[MusicModuleServer] DB query failed: {exc}")
                return 0

            to_fix = [row for row in candidates if '://' not in (row.file_path or '')]
            total = len(to_fix)
            if total == 0:
                return 0

            print(f"[MusicModuleServer] Normalizing {total} legacy file_path values to VFS URLs.")
            for i, row in enumerate(to_fix):
                ctx.check()
                ctx.update((i + 1) / total, f'Normalizing path {i + 1}/{total}')
                row.file_path = _normalize_path(row.file_path)

            db_models.db.session.commit()
            print(f"[MusicModuleServer] Normalized {total} paths.")
            return total

        def _check_if_migration_needed():
            # Path normalization is needed if any MusicLibrary row still has a
            # relative (non-VFS-URL) file_path.
            try:
                rel_count = db_models.MusicLibrary.query.filter(
                    db_models.MusicLibrary.file_path.isnot(None),
                    ~db_models.MusicLibrary.file_path.like('%://%')
                ).count()
            except Exception as exc:
                print(f"[MusicModuleServer] DB query failed: {exc}")
                rel_count = 0
            if rel_count > 0:
                return True

            # Otherwise, check whether any rating still needs copying.
            try:
                old_entries = db_models.MusicLibrary.query.filter(
                    db_models.MusicLibrary.user_rating.isnot(None)
                    | db_models.MusicLibrary.model_rating.isnot(None)
                ).all()
            except Exception as exc:
                print(f"[MusicModuleServer] DB query failed: {exc}")
                return False

            for old_entry in old_entries:
                if not old_entry.file_path:
                    continue
                new_entry = main_db_models.FilesLibrary.query.filter_by(
                    file_path=old_entry.file_path
                ).first()
                needs_user = old_entry.user_rating is not None and (
                    not new_entry or new_entry.user_rating is None
                )
                needs_model = old_entry.model_rating is not None and (
                    not new_entry or new_entry.model_rating is None
                )
                if needs_user or needs_model:
                    return True
            return False

        def _copy_ratings_from_old_table(ctx):
            # Pass 1: normalize MusicLibrary paths first (so lookups below match).
            _normalize_old_paths(ctx)

            # Pass 2: copy ratings into FilesLibrary, keyed by the normalized path.
            try:
                old_entries = db_models.MusicLibrary.query.filter(
                    db_models.MusicLibrary.user_rating.isnot(None)
                    | db_models.MusicLibrary.model_rating.isnot(None)
                ).all()
            except Exception as exc:
                print(f"[MusicModuleServer] DB query failed: {exc}")
                return

            total = len(old_entries)
            if total == 0:
                print("[MusicModuleServer] No rated tracks found in old table.")
                return

            print(f"[MusicModuleServer] {total} rated tracks found in old table.")
            for i, old_entry in enumerate(old_entries):
                ctx.check()
                ctx.update((i + 1) / total, f'Copying rating for {i + 1}/{total}: {old_entry.file_path}')

                if not old_entry.file_path:
                    continue

                # file_path is now normalized (full VFS URL) after Pass 1.
                new_entry = main_db_models.FilesLibrary.query.filter_by(
                    file_path=old_entry.file_path
                ).first()
                if new_entry:
                    # Don't overwrite existing ratings — only fill in missing ones
                    if new_entry.user_rating is None:
                        new_entry.user_rating = old_entry.user_rating
                        new_entry.user_rating_date = old_entry.user_rating_date
                    if new_entry.model_rating is None:
                        new_entry.model_rating = old_entry.model_rating
                        new_entry.model_hash = old_entry.model_hash
                else:
                    new_entry = main_db_models.FilesLibrary(
                        file_path=old_entry.file_path,
                        hash=old_entry.hash,
                        hash_algorithm=old_entry.hash_algorithm,
                        user_rating=old_entry.user_rating,
                        user_rating_date=old_entry.user_rating_date,
                        model_rating=old_entry.model_rating,
                        model_hash=old_entry.model_hash,
                    )
                    main_db_models.db.session.add(new_entry)

            main_db_models.db.session.commit()
            print("[MusicModuleServer] Ratings copied successfully.")

        if _check_if_migration_needed():
            self.app.task_manager.submit(
                'MusicModuleServer: Copy ratings from old table', _copy_ratings_from_old_table
            )

    # ------------------------------------------------------------------
    # MODEL RATING PIPELINE
    # ------------------------------------------------------------------

    def update_model_ratings(self, files_list, ctx=None, *, user_id=None, model_path=None):
        """
        Re-compute AI model ratings for the given files and persist them into
        FilesLibrary (keyed by user_id + file_path).

        Music-specific pipeline (kept from the legacy module):
          1. Compute CLAP audio embeddings (fast — disk-cached).
          2. Pre-populate the embedding-proxy cache (CLAP tags + fingerprint).
          3. Build a text description (incl. proxy section) + Jina embedding.
          4. Predict with the universal evaluator and persist.
        """
        print(f'[MusicModuleServer] update_model_ratings (user_id={user_id})')

        _progress = [0.0]

        def _status(msg):
            if ctx is not None:
                ctx.update(_progress[0], msg)
            else:
                self.cse.show_search_status(msg)

        def _check_if_paused():
            if ctx is not None:
                ctx.check()

        _embedding_callback = EmbeddingGatheringCallback(_status)

        if user_id is None:
            user_id = get_current_user_id()
        if user_id is None:
            return
        if model_path:
            model_hash = self.music_evaluator.load_if_exists(model_path)
        else:
            model_hash = self.music_evaluator.hash
        # Skip if the universal evaluator has not been trained yet
        if model_hash is None:
            print('[MusicModuleServer] Universal evaluator not trained yet. Skipping model rating update.')
            return

        files_list_hash_map = {}
        for ind, file_path in enumerate(files_list):
            _check_if_paused()
            _progress[0] = (ind + 1) / len(files_list) * 0.1
            _status(f"Computing files hashes {ind + 1}/{len(files_list)}")
            file_hash = self.music_search_engine.get_file_hash(file_path)
            files_list_hash_map[file_path] = file_hash

        # Step 1: Compute content embeddings (fast — results are disk-cached)
        _progress[0] = 0.1
        _status(f"Computing content embeddings for {len(files_list)} files...")
        embeddings = self.music_search_engine.process_files(
            files_list, callback=_embedding_callback, media_folder=self.media_directory
        )  # list of per-file chunk vectors


        # Step 3: Build text descriptions (includes proxy section) + Jina embed
        _progress[0] = 0.4
        _status(f"Computing metadata embeddings for {len(files_list)} files...")
        all_embeddings = []
        embedding_dim = self.metadata_search_engine.embedder.embedding_dim or 1024
        for ind, full_path in enumerate(files_list):
            _check_if_paused()
            _progress[0] = 0.4 + (ind + 1) / len(files_list) * 0.3
            _status(f"Computing metadata embeddings {ind + 1}/{len(files_list)}")
            try:
                description = self.metadata_search_engine.generate_full_description(
                    full_path,
                    generate_desc_if_not_in_cache=False,
                )
                chunk_embeddings = self.metadata_search_engine.embedder.embed_text(description)
                if chunk_embeddings is not None and len(chunk_embeddings) > 0:
                    all_embeddings.append(np.array(chunk_embeddings, dtype=np.float32))
                else:
                    all_embeddings.append(np.zeros((1, embedding_dim), dtype=np.float32))
            except Exception as e:
                print(f"[MusicModuleServer] Embedding failed for {full_path}: {e}")
                all_embeddings.append(np.zeros((1, embedding_dim), dtype=np.float32))

        # Step 4: Predict with the universal evaluator and persist into FilesLibrary
        # Silent until now: the status still read "computing metadata
        # embeddings" while this ran, so a pause here looked like a hang.
        _status(f"Scoring {len(all_embeddings)} music with the evaluator...")
        model_ratings = self.music_evaluator.predict(all_embeddings)

        _progress[0] = 0.7
        _status("Updating model ratings of files...")
        new_items = []
        update_items = []
        for ind, full_path in enumerate(files_list):
            _check_if_paused()
            model_rating = float(model_ratings[ind])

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
                    "hash": files_list_hash_map[full_path],
                    "hash_algorithm": self.music_search_engine.get_hash_algorithm(),
                    "file_path": full_path,
                    "model_rating": model_rating,
                    "model_hash": model_hash,
                }
                new_items.append(main_db_models.FilesLibrary(**file_data))

            _progress[0] = 0.7 + (ind + 1) / len(files_list) * 0.3
            _status(f"Updated model ratings for {ind + 1}/{len(files_list)} files.")

        if update_items:
            main_db_models.db.session.bulk_save_objects(update_items)
        if new_items:
            main_db_models.db.session.bulk_save_objects(new_items)
        main_db_models.db.session.commit()

    # ------------------------------------------------------------------
    # PLAY-TRACKING HELPERS (MusicLibrary, joined by file_path)
    # ------------------------------------------------------------------

    def _get_or_create_play_record(self, file_path, file_hash, *, user_id=None):
        """Return the MusicLibrary play-tracking row for (user_id, file_path),
        reclaiming a legacy hash-keyed row if one exists, or creating a minimal one.

        Legacy rows (written by the pre-refactor code) were keyed by ``hash``
        and may have a NULL/stale ``file_path``, so a plain ``filter_by(file_path=...)``
        would miss them — resetting play counters and risking an IntegrityError on the
        unique ``(user_id, hash)`` constraint when a duplicate row is inserted. We therefore
        fall back to a hash lookup and backfill the new ``file_path`` key in place.
        """
        uid = user_id if user_id is not None else get_current_user_id()
        record = db_models.MusicLibrary.query.filter_by(user_id=uid, file_path=file_path).first()
        if record is None and file_hash is not None:
            record = db_models.MusicLibrary.query.filter_by(user_id=uid, hash=file_hash).first()
            if record is not None:
                record.file_path = file_path  # reclaim legacy row under the new key

        if record is None:
            record = db_models.MusicLibrary(
                user_id=uid,
                hash=file_hash,
                hash_algorithm=self.music_search_engine.get_hash_algorithm(),
                file_path=file_path,
                full_play_count=0,
                skip_count=0,
            )
            db_models.db.session.add(record)

        db_models.db.session.commit()
        return record

    # -------------------------------------------------------------------------
    # SOCKET EVENT HANDLERS
    # -------------------------------------------------------------------------

    def handle_get_folders(self, data):
        """Returns a list of folders in the specified path."""
        path = data.get('path', '')
        return self.file_manager.get_folders(path)

    def handle_get_files(self, data):
        """Scans the requested path and returns module-related files."""
        # Music-specific filters
        def filter_by_length(all_files, text_query):
            self.cse.show_search_status("Gathering durations for sorting...")

            durations = {}
            progress_callback = SortingProgressCallback(
                self.cse.show_search_status, operation_name="Gathering music duration "
            )
            for ind, full_path in enumerate(all_files):
                file_metadata = self.music_search_engine.get_metadata(full_path)
                if 'duration' not in file_metadata:
                    raise Exception(f"Duration not found for file: {full_path}")

                durations[full_path] = file_metadata['duration']
                progress_callback(ind + 1, len(all_files))

            none_durations = [fp for fp, d in durations.items() if d is None]
            if none_durations:
                print("Files with None duration:", none_durations)

            return [durations.get(fp) for fp in all_files]

        current_user = get_current_user()
        current_uid = getattr(current_user, 'id', None)
        user_model_hash = (
            self.music_evaluator.get_model_hash_for_path(
                get_user_paths(current_user, app=self.app).evaluator_model_path
            )
            if current_user is not None and not getattr(current_user, 'is_ephemeral', False)
            else None
        )

        def filter_by_recommendation(all_files, text_query):
            all_paths = list(all_files)

            self.cse.show_search_status("Filtering by recommendation: loading play data from DB")
            music_data = (
                db_models.MusicLibrary.query.with_entities(
                    db_models.MusicLibrary.file_path,
                    db_models.MusicLibrary.hash,
                    db_models.MusicLibrary.user_rating,
                    db_models.MusicLibrary.model_rating,
                    db_models.MusicLibrary.full_play_count,
                    db_models.MusicLibrary.skip_count,
                    db_models.MusicLibrary.last_played,
                ).filter(
                    db_models.MusicLibrary.user_id == current_uid,
                    db_models.MusicLibrary.file_path.in_(all_paths),
                ).all()
                if current_uid is not None
                else []
            )

            # Reclaim legacy hash-keyed rows (stale/NULL file_path) so their play data
            # participates in the recommendation sort. Compute hashes only for the paths
            # that the file_path query did NOT already cover.
            covered_paths = {row.file_path for row in music_data}
            missing_paths = [p for p in all_paths if p not in covered_paths]
            legacy_rows = []
            if missing_paths and current_uid is not None:
                hash_to_path = {}
                for p in missing_paths:
                    h = self.music_search_engine.get_file_hash(p)
                    if h is not None:
                        hash_to_path[h] = p
                if hash_to_path:
                    legacy_rows = db_models.MusicLibrary.query.with_entities(
                        db_models.MusicLibrary.file_path,
                        db_models.MusicLibrary.hash,
                        db_models.MusicLibrary.user_rating,
                        db_models.MusicLibrary.model_rating,
                        db_models.MusicLibrary.full_play_count,
                        db_models.MusicLibrary.skip_count,
                        db_models.MusicLibrary.last_played,
                    ).filter(
                        db_models.MusicLibrary.user_id == current_uid,
                        db_models.MusicLibrary.hash.in_(list(hash_to_path.keys())),
                    ).all()
                    # Re-key legacy rows by their canonical path so they merge below.
                    legacy_rows = [
                        (hash_to_path[r.hash], r) for r in legacy_rows if r.hash in hash_to_path
                    ]

            # Ratings live in FilesLibrary; merge them onto the play-tracking rows.
            rating_data = (
                main_db_models.FilesLibrary.query.with_entities(
                    main_db_models.FilesLibrary.file_path,
                    main_db_models.FilesLibrary.user_rating,
                    main_db_models.FilesLibrary.model_rating,
                ).filter(
                    main_db_models.FilesLibrary.user_id == current_uid,
                    main_db_models.FilesLibrary.file_path.in_(all_paths),
                ).all()
                if current_uid is not None
                else []
            )

            # Start from play-tracking rows (carry full_play_count / skip_count / last_played)
            path_to_data = {
                row.file_path: {
                    'file_path': row.file_path,
                    'user_rating': row.user_rating,
                    'model_rating': row.model_rating,
                    'full_play_count': row.full_play_count,
                    'skip_count': row.skip_count,
                    'last_played': row.last_played,
                }
                for row in music_data
            }
            # Merge in reclaimed legacy hash-keyed rows under their canonical path.
            for canonical_path, row in legacy_rows:
                path_to_data[canonical_path] = {
                    'file_path': canonical_path,
                    'user_rating': row.user_rating,
                    'model_rating': row.model_rating,
                    'full_play_count': row.full_play_count,
                    'skip_count': row.skip_count,
                    'last_played': row.last_played,
                }
            # Overlay authoritative ratings from FilesLibrary
            for row in rating_data:
                entry = path_to_data.setdefault(row.file_path, {
                    'file_path': row.file_path, 'user_rating': None, 'model_rating': None,
                    'full_play_count': 0, 'skip_count': 0, 'last_played': None,
                })
                entry['user_rating'] = row.user_rating
                entry['model_rating'] = row.model_rating

            full_music_data_for_sorting = [
                path_to_data.get(fp, {
                    'file_path': fp, 'user_rating': None, 'model_rating': None,
                    'full_play_count': 0, 'skip_count': 0, 'last_played': None,
                })
                for fp in all_paths
            ]

            self.cse.show_search_status("Filtering by recommendation: sorting files")
            scores = sort_files_by_recommendation(all_paths, full_music_data_for_sorting)
            return scores

        # Define available filters
        filters = {
            "by_file": self.common_filters.filter_by_file,
            "by_text": self.common_filters.filter_by_text,
            "file_size": self.common_filters.filter_by_file_size,
            "length": filter_by_length,
            "similarity": self.common_filters.filter_by_similarity,
            "random": self.common_filters.filter_by_random,
            "rating": self.common_filters.filter_by_rating,
            "recommendation": filter_by_recommendation,
        }

        # Gather domain-specific file information (single-arg, per FileManager contract)
        def get_file_info(full_path):
            # Ratings come from FilesLibrary (scoped to current user)
            files_item = (
                main_db_models.FilesLibrary.query.filter_by(
                    user_id=current_uid, file_path=full_path
                ).first()
                if current_uid is not None
                else None
            )
            user_rating = files_item.user_rating if files_item else None
            model_rating = files_item.model_rating if files_item else None
            rating_is_stale = (
                model_rating is not None
                and user_model_hash is not None
                and files_item is not None
                and files_item.model_hash != user_model_hash
            )

            # Play-tracking comes from MusicLibrary (scoped to current user). Prefer
            # the file_path key; fall back to a hash lookup so legacy hash-keyed rows
            # (with a stale/NULL file_path) still surface their play data in the grid.
            play_item = None
            if current_uid is not None:
                play_item = db_models.MusicLibrary.query.filter_by(
                    user_id=current_uid, file_path=full_path
                ).first()
                if play_item is None:
                    file_hash = self.music_search_engine.get_file_hash(full_path)
                    if file_hash is not None:
                        play_item = db_models.MusicLibrary.query.filter_by(
                            user_id=current_uid, hash=file_hash
                        ).first()

            last_played = "Never"
            full_play_count = 0
            skip_count = 0
            if play_item:
                full_play_count = play_item.full_play_count or 0
                skip_count = play_item.skip_count or 0
                if play_item.last_played:
                    last_played_timestamp = play_item.last_played.timestamp()
                    last_played = time_difference(last_played_timestamp, datetime.datetime.now().timestamp())

            audiofile_data = self.music_search_engine.get_metadata(full_path)

            return {
                "user_rating": user_rating,
                "model_rating": model_rating,
                "rating_is_stale": rating_is_stale,
                "full_play_count": full_play_count,
                "skip_count": skip_count,
                "last_played": last_played,
                "audiofile_data": audiofile_data,
                "length": convert_length(audiofile_data['duration']),
            }

        _allowed = {'path', 'pagination', 'limit', 'text_query', 'seed', 'mode', 'order', 'temperature'}
        input_params = {k: v for k, v in (data or {}).items() if k in _allowed}
        input_params.update({
            "filters": filters,
            "get_file_info": get_file_info,
        })
        return self.file_manager.get_files(**input_params)

    def handle_get_song_details(self, data):
        """Returns detailed metadata + ratings for a single track."""
        file_path = (data or {}).get('file_path', '')
        try:
            authz = SecurityManager.authorize_path(self.app, file_path)
        except PathTraversalError as exc:
            print(f"[Security][MusicModuleServer] Blocked unauthorized song details request: {exc}")
            return {'error': 'Forbidden'}

        canonical_path = authz.normalized_url
        audiofile_data = self.music_search_engine.get_metadata(canonical_path)
        audiofile_data['hash'] = self.music_search_engine.get_file_hash(canonical_path)

        uid = get_current_user_id()
        files_item = (
            main_db_models.FilesLibrary.query.filter_by(
                user_id=uid, file_path=canonical_path
            ).first()
            if uid is not None
            else None
        )
        audiofile_data['user_rating'] = files_item.user_rating if files_item else None
        audiofile_data['model_rating'] = files_item.model_rating if files_item else None
        audiofile_data['file_path'] = file_path

        self.socketio.emit(
            'emit_music_page_show_song_details',
            audiofile_data,
            room=getattr(request, 'sid', None),
        )

    def handle_set_play_rate(self, data):
        """Increments full_play_count or skip_count when a song ends / is skipped."""
        if not data:
            return

        file_path = data.get('file_path')
        skip_score_change = data.get('skip_score_change')
        if file_path is None:
            return

        try:
            authz = SecurityManager.authorize_path(self.app, file_path)
        except PathTraversalError as exc:
            print(f"[Security][MusicModuleServer] Blocked unauthorized play rate update: {exc}")
            return {'error': 'Forbidden'}

        user = get_current_user()
        if user is None or getattr(user, 'is_ephemeral', False):
            return
        canonical_path = authz.normalized_url
        print('[MusicModuleServer] Set song play rate:', canonical_path, skip_score_change)
        file_hash = self.music_search_engine.get_file_hash(canonical_path)
        song = self._get_or_create_play_record(canonical_path, file_hash, user_id=user.id)

        if skip_score_change == 1:
            song.full_play_count = (song.full_play_count or 0) + 1
        if skip_score_change == -1:
            song.skip_count = (song.skip_count or 0) + 1

        db_models.db.session.commit()

    def handle_song_start_playing(self, data):
        """Records that a track started playing (updates last_played in MusicLibrary).

        The frontend sends ``{ file_path: ... }``. Legacy callers that sent a bare
        hash are no longer supported (path is the canonical key now).
        """
        if not isinstance(data, dict) or data.get('file_path') is None:
            print('[MusicModuleServer] song_start_playing: no file_path provided, skipping.')
            return

        file_path = data.get('file_path')
        try:
            authz = SecurityManager.authorize_path(self.app, file_path)
        except PathTraversalError as exc:
            print(f"[Security][MusicModuleServer] Blocked unauthorized song_start_playing: {exc}")
            return {'error': 'Forbidden'}

        user = get_current_user()
        if user is None or getattr(user, 'is_ephemeral', False):
            return
        canonical_path = authz.normalized_url
        file_hash = self.music_search_engine.get_file_hash(canonical_path)
        song = self._get_or_create_play_record(canonical_path, file_hash, user_id=user.id)

        song.last_played = datetime.datetime.now()
        db_models.db.session.commit()

    def handle_get_path_to_media_folder(self, data=None):
        self.socketio.emit(
            'emit_music_page_show_path_to_media_folder',
            self.cfg.music.media_directory,
            room=getattr(request, 'sid', None),
        )

    def handle_update_path_to_media_folder(self, new_path):
        user = get_current_user()
        if user is None or not getattr(user, 'is_admin', False):
            print("[Security][MusicModuleServer] Blocked non-admin media folder update")
            return {'error': 'Forbidden'}
        try:
            authz = SecurityManager.authorize_path(self.app, new_path)
        except PathTraversalError as exc:
            print(f"[Security][MusicModuleServer] Blocked media folder update outside allowed roots: {exc}")
            return {'error': 'Forbidden'}

        self.cfg.music.media_directory = authz.normalized_url
        self.media_directory = authz.normalized_url

        self.socketio.emit(
            'emit_music_page_show_path_to_media_folder',
            self.cfg.music.media_directory,
            room=getattr(request, 'sid', None),
        )

    def handle_open_file_in_folder(self, file_path):
        try:
            authz = SecurityManager.authorize_path(self.app, file_path, require_local=True)
        except PathTraversalError as exc:
            print(f"[Security][MusicModuleServer] Blocked open_file_in_folder: {exc}")
            return {'error': 'Forbidden'}
        # Reuse the shared implementation in src.file_manager
        import src.file_manager as file_manager
        file_manager.open_file_in_folder(authz.local_path)


# -------------------------------------------------------------------------
# MODULE FACTORY ENTRY POINT
# -------------------------------------------------------------------------
def register_module(app, socketio, cfg, data_folder):
    """
    Standardized entry point called by the ExtensionManager.
    It instantiates the controller and boots it up.
    """
    module_server = MusicModuleServer(app, socketio, cfg, data_folder)
    module_server.initialize()
    return module_server
