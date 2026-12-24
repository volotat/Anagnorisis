"""
module_helpers.py — Shared helpers that eliminate boilerplate across modules.

Each function either registers socket handlers or returns a callable that
can be passed to ``Scheduler``.
"""

import os
import fs
from flask import current_app
from omegaconf import OmegaConf
import random

from anagnorisis_core.storage.file_paths import PathTraversalError
from src.app_factory.security_manager import SecurityManager
from src.user_context import get_current_user

# ---------------------------------------------------------------------------
# .meta file handlers + full description handler
# ---------------------------------------------------------------------------

def register_meta_handlers(socketio, module_name, metadata_search):
    """Register get/save .meta and get_full_description socket handlers.

    Args:
        socketio:        Flask-SocketIO instance.
        module_name:     e.g. ``"images"`` — used to build event names.
        metadata_search: MetadataSearch instance.
    """
    prefix = f'emit_{module_name}_page'

    @socketio.on(f'{prefix}_get_external_metadata_file_content')
    def get_external_metadata_file_content(file_path):
        try:
            authz = SecurityManager.authorize_path(
                current_app._get_current_object(),
                file_path,
                allow_module_sidecars=True,
            )
            meta_authz = SecurityManager.authorize_path(
                current_app._get_current_object(),
                authz.normalized_url + ".meta",
                allow_module_sidecars=True,
            )
        except PathTraversalError as e:
            print(f"[Security] Blocked unauthorized .meta read for {file_path}: {e}")
            return {"content": "", "file_path": file_path, "error": "Forbidden"}

        content = ""
        try:
            with fs.open_fs(meta_authz.base_url) as my_fs:
                if my_fs.exists(meta_authz.path_in_fs):
                    with my_fs.open(meta_authz.path_in_fs, 'rb') as f:
                        content = f.read().decode('utf-8', errors='replace')
            print(f"Read external metadata for {meta_authz.normalized_url}")
        except Exception as e:
            print(f"Error reading external metadata for {file_path}: {e}")
        return {"content": content, "file_path": file_path}

    @socketio.on(f'{prefix}_save_external_metadata_file_content')
    def save_external_metadata_file_content(data):
        # .meta sidecars hold objective shared metadata; only Admins may edit them.
        user = get_current_user()
        if user is None or not getattr(user, 'can_edit_meta', False):
            print("[Security] Blocked non-admin .meta write attempt")
            return {"error": "Forbidden: read-only user cannot modify metadata files"}

        file_path = (data or {}).get('file_path', '')
        metadata_content = (data or {}).get('metadata_content', '')
        try:
            app_obj = current_app._get_current_object()
            authz = SecurityManager.authorize_path(
                app_obj,
                file_path,
                require_local=True,
                allow_module_sidecars=True,
            )
            meta_authz = SecurityManager.authorize_path(
                app_obj,
                authz.normalized_url + ".meta",
                require_local=True,
                allow_module_sidecars=True,
            )
        except PathTraversalError as e:
            print(f"[Security] Blocked unauthorized .meta write for {file_path}: {e}")
            return {"error": "Forbidden"}

        metadata_file_path = meta_authz.local_path
        try:
            # Parent directory must already exist inside the authorized root; do not
            # create arbitrary nested directories from client input.
            parent_dir = os.path.dirname(metadata_file_path)
            if not os.path.isdir(parent_dir):
                return {"error": "Parent directory does not exist"}
            with open(metadata_file_path, 'w', encoding='utf-8') as f:
                f.write(str(metadata_content))
            print(f"Saved metadata for {authz.normalized_url}")
            # The sidecar is part of the description but not of its cache key
            # (stat-ing every .meta on every probe would mean a network call per
            # remote file), so the one place that knows it changed drops the
            # stale embedding here.
            metadata_search.invalidate(file_path)
            return {"ok": True}
        except Exception as e:
            print(f"Error saving metadata for {file_path}: {e}")
            return {"error": "Failed to save metadata"}

    @socketio.on(f'{prefix}_get_full_metadata_description')
    def get_full_metadata_description(file_path):
        try:
            SecurityManager.authorize_path(
                current_app._get_current_object(),
                file_path,
                allow_module_sidecars=True,
            )
        except PathTraversalError as e:
            print(f"[Security] Blocked unauthorized description read for {file_path}: {e}")
            return {"content": "", "file_path": file_path, "error": "Forbidden"}

        content = metadata_search.generate_full_description(
            file_path, generate_desc_if_not_in_cache=False
        )
        return {"content": content, "file_path": file_path}


# ---------------------------------------------------------------------------
# Scheduled task factories
# ---------------------------------------------------------------------------

from src.file_manager import FileManager

def make_scheduled_embedding_check(app, label, file_manager: FileManager, engine, cfg, cfg_key):
    """Return a callable for ``Scheduler`` that finds files without cached
    embeddings and submits an embedding task to ``app.task_manager``.

    The walker is hard-coded to ``osfs:///mnt/media/`` — i.e. LOCAL files only.
    A content embedding is made from the file's own bytes, so including a
    remote file here would mean downloading it. Remote files
    only get an embedding if the user explicitly opens them in a context
    that triggers MemorySystem (direct user action), or if they are
    accessed through the search hot path which embeds the query on CPU.

    Capped per cycle via ``cfg.<cfg_key>.embedding_update_batch_size``
    so a single run cannot monopolise the task queue. Whatever isn't
    processed this cycle is picked up on the next scheduled tick.
    """
    def _check_and_submit_embedding():
        if not engine.model_hash:
            return

        media_formats = OmegaConf.select(cfg, f'{cfg_key}.media_formats', default=[]) or []
        all_files = file_manager._walk_files_cached("osfs:///mnt/media/", set(media_formats)) #file_manager.media_directory
        if not all_files:
            return

        # Cheap probe — RAM-only, stat-based cache key, no model load.
        unindexed = []
        for fp in all_files:
            cache_key = engine.make_embedding_cache_key(fp)
            if engine._fast_cache.get(cache_key) is None:
                unindexed.append(fp)

        if not unindexed:
            return

        total = len(unindexed)

        # --- cap the per-cycle batch so we never monopolise the queue ---
        batch_cfg = OmegaConf.select(cfg, f'{cfg_key}.embedding_update_batch_size', default=None)
        batch_size = min(batch_cfg, total) if batch_cfg else total

        # Sample files randomly to ensure that all folders gets roughly equal indexing distribution
        batch = random.sample(unindexed, batch_size)
        # -------------------------------------------------------------------------

        base_name = f'{label}: compute missing embeddings'
        count_str = f'{batch_size} of {total}' if batch_size < total else f'{total}'

        def task(ctx):
            ctx.update(0.0, f'Computing embeddings for {batch_size} of {total} files...')
            try:
                engine.process_files(
                    batch,
                    callback=lambda i, n: ctx.update(
                        i / n, f'Computing embeddings for {i+1}/{n} of {total}...'
                    ),
                    media_folder=file_manager.media_directory,
                    generate_embs_if_not_in_cache=True,
                )
            except Exception as e:
                print(f'[{label}: embedding] Failed: {e}')

        return app.task_manager.submit(f'{base_name} ({count_str})', task)

    return _check_and_submit_embedding

def make_scheduled_rating_check(app, label, file_manager: FileManager, evaluator, cfg, cfg_key, update_model_ratings_fn):
    """Return a callable for ``Scheduler`` that submits per-user rating tasks.

    Iterates over every active permanent user who has trained a personal
    ``universal_evaluator.pt`` inside ``project_config/users/<username>/models/``,
    checks only files inside that user's allowed folders, and scores them with
    that user's own model checkpoint.

    Args:
        app:                      Flask app (must have ``app.task_manager``).
        label:                    Human label, e.g. ``"Images"``.
        file_manager:             FileManager instance for this module.
        evaluator:                UniversalEvaluator proxy instance.
        cfg:                      OmegaConf config object.
        cfg_key:                  Config prefix, e.g. ``"images"``.
        update_model_ratings_fn:  Callable ``(files_list, ctx=..., user_id=..., model_path=...)``.
    """
    from src.db_models import User
    from src.user_context import get_user_allowed_roots, get_user_paths

    def _check_and_submit_rating():
        with app.app_context():
            users = User.query.filter_by(is_active_flag=True).all()
            if not users:
                return

            last_task_id = None
            batch_cfg = OmegaConf.select(cfg, f'{cfg_key}.rating_update_batch_size', default=None)

            for user in users:
                if not getattr(user, 'can_train_model', False):
                    continue
                user_paths = get_user_paths(user, app=app, create=False)
                model_path = user_paths.evaluator_model_path
                model_hash = evaluator.get_model_hash_for_path(model_path)
                if model_hash is None:
                    continue  # this user has not trained a personal evaluator yet

                allowed_roots = None if user.is_admin else get_user_allowed_roots(app, user)
                if allowed_roots is not None and not allowed_roots:
                    continue

                candidates = file_manager.get_unrated_files(
                    model_hash,
                    user_id=user.id,
                    allowed_roots=allowed_roots,
                )
                total = len(candidates)
                if total == 0:
                    continue

                batch_size = min(batch_cfg, total) if batch_cfg else total
                count_str = f"{batch_size} of {total}" if batch_size < total else f"{total}"
                uid = user.id
                uname = user.username
                mpath = model_path
                batch_files = list(candidates[:batch_size])

                def _make_task(files_list, target_uid, target_mpath, target_total):
                    def task(ctx):
                        ctx.update(0.0, f'Rating {len(files_list)} of {target_total} files...')
                        update_model_ratings_fn(
                            files_list,
                            ctx=ctx,
                            user_id=target_uid,
                            model_path=target_mpath,
                        )
                    return task

                last_task_id = app.task_manager.submit(
                    f'{label}: rate unrated files [{uname}] ({count_str})',
                    _make_task(batch_files, uid, mpath, total),
                )
            return last_task_id

    return _check_and_submit_rating
