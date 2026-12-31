import datetime
import math
import xxhash
import fs
import src.db_models as db_models
import anagnorisis_core.storage.virtual_file_system as vfs
from anagnorisis_core.storage.file_paths import PathTraversalError
from src.app_factory.security_manager import SecurityManager
from src.user_context import get_current_user, get_user_paths

# --------------- Fast Soft-Hashing Mechanism -----------------
# Content identity lives in the core, so the CLI, the annotator and the app
# all name a file the same way. Memory files are named after this hash, so a
# second implementation drifting would orphan ratings.
from anagnorisis_core.storage.soft_hash import (
    SOFT_HASH_ALGORITHM, SOFT_HASH_BLOCK_SIZE, SOFT_HASH_SAMPLES,
    get_file_soft_hash as _core_get_file_soft_hash,
)


class EventManager:
    """Manages file-related operations, including secure access, rating, and database interactions."""

    # Sampling params (tuned for speed vs. collision resistance)
    soft_hash_block_size = SOFT_HASH_BLOCK_SIZE
    soft_hash_samples = SOFT_HASH_SAMPLES
    soft_hash_algorithm = SOFT_HASH_ALGORITHM

    @classmethod
    @staticmethod
    def get_file_soft_hash(file_path: str) -> str:
        """Content fingerprint of a file. See anagnorisis_core.storage.soft_hash."""
        return _core_get_file_soft_hash(file_path)

    @classmethod
    def rate_file(cls, app, user, file_path: str, file_rating) -> dict:
        """Persist a 0-10 rating for *file_path* scoped to *user* (DB + MemorySystem).

        Shared by both the Socket.IO ``emit_set_file_rating`` handler and the
        REST ``POST /api/v1/media/rate`` endpoint so desktop, TV, and mobile
        clients always share identical validation and memory persistence.
        """
        if user is None or not getattr(user, 'can_rate_files', False):
            return {'error': 'Forbidden'}

        if not file_path or file_rating is None:
            return {'error': 'Invalid rating payload'}

        try:
            authz = SecurityManager.authorize_path(
                app, file_path, user=user, allow_module_sidecars=True
            )
        except PathTraversalError as exc:
            print(f"[Security] Blocked unauthorized rating target: {exc}")
            return {'error': 'Forbidden'}

        try:
            numeric_rating = float(file_rating)
            if not math.isfinite(numeric_rating) or numeric_rating < 0.0 or numeric_rating > 10.0:
                return {'error': 'Rating out of range'}
        except (TypeError, ValueError):
            return {'error': 'Invalid rating value'}

        file_path = authz.normalized_url

        # Ephemeral guests (future public demo mode) never write to SQLite or disk
        if getattr(user, 'is_ephemeral', False):
            return {'ok': True, 'ephemeral': True, 'file_path': file_path, 'rating': numeric_rating}

        file_soft_hash = cls.get_file_soft_hash(file_path)

        print(f'[AppFactory:FileManager] Set file rating ({user.username}):', file_path, numeric_rating)

        files_db_item = db_models.FilesLibrary.query.filter_by(
            user_id=user.id, file_path=file_path
        ).first()

        if files_db_item is None:
            # Create new instance if there is no entry in the database for this user
            files_data = {
                "user_id": user.id,
                "hash": file_soft_hash,
                "hash_algorithm": cls.soft_hash_algorithm,
                "file_path": file_path,
                "user_rating": numeric_rating,
                "user_rating_date": datetime.datetime.now()
            }
            files_db_item = db_models.FilesLibrary(**files_data)
            db_models.db.session.add(files_db_item)
            db_models.db.session.commit()
        else:
            files_db_item.hash = file_soft_hash
            files_db_item.hash_algorithm = cls.soft_hash_algorithm
            files_db_item.user_rating = numeric_rating
            files_db_item.user_rating_date = datetime.datetime.now()
            db_models.db.session.commit()

        # Write/refresh the durable memory .md for this user (background task,
        # non-blocking) under project_config/users/<username>/memory/.
        # The rating is stored as the first line of the .md and stripped
        # before embedding at train time, so the evaluator never sees the
        # score in the text it predicts.
        memory_system = getattr(app, 'memory_system', None)
        if memory_system is not None:
            user_paths = get_user_paths(user, app=app, create=True)
            memory_system.save_memory(
                file_path,
                numeric_rating,
                soft_hash=file_soft_hash,
                memory_dir=user_paths.memory,
                username=user.username,
            )

        return {'ok': True, 'file_path': file_path, 'rating': numeric_rating}

    @classmethod
    def init_socket_events(cls, app, socketio):
        """Initializes FileManager socket events."""

        @socketio.on('emit_set_file_rating')
        def set_file_rating(data):
            user = get_current_user()
            file_path = (data or {}).get('file_path')
            file_rating = (data or {}).get('rating')
            return cls.rate_file(app, user, file_path, file_rating)