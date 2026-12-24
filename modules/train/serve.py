from datetime import datetime
import src.db_models
import datasets
import random
import json

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoTokenizer
from peft import PeftModel, LoraConfig
from transformers import TrainingArguments
from trl import SFTTrainer
import trl

import os
import shutil
import numpy as np

import transformers
#import llm_engine

from flask import request
from omegaconf import OmegaConf
from src.user_context import get_current_user, get_user_paths

from sklearn.model_selection import train_test_split
from tqdm import tqdm

import pandas as pd


# Check if module exists before importing
try:
    import modules.music.train
except ImportError:
    print("modules.music.train module not found. Music evaluator training will be unavailable.")

try:
    import modules.images.train
except ImportError:
    print("modules.images.train module not found. Image evaluator training will be unavailable.")

try:
    import anagnorisis_core.ratings.training
except ImportError:
    print("anagnorisis_core.ratings.training module not found. Universal evaluator training will be unavailable.")

import time

def init_socket_events(socketio, cfg=None, app=None, data_folder='./project_data'):
    '''data = {
        'train_loss_hist': self.train_loss_hist,
        'eval_loss_hist': self.eval_loss_hist,
        'percent': percent * 100
    }
    socketio.emit("emit_display_loss_data", data) '''

    task_manager = app.task_manager

    def _make_train_callback(ctx, train_accuracy_hist, test_accuracy_hist, user_room):
        """Return a training progress callback that feeds both this user's Train
        page chart (scoped to *user_room*) and the Admin Task Manager modal."""
        last_emit = [0.0]

        def callback(status, percent, baseline_accuracy, train_accuracy=None, test_accuracy=None):
            if train_accuracy is not None and test_accuracy is not None:
                train_accuracy_hist.append(train_accuracy * 100)
                test_accuracy_hist.append(test_accuracy * 100)
            now = time.time()
            if now - last_emit[0] >= 1:
                last_emit[0] = now
                data = {
                    'status': status,
                    'percent': percent * 100,
                    'baseline_accuracy': baseline_accuracy * 100,
                    'train_accuracy_hist': list(train_accuracy_hist),
                    'test_accuracy_hist': list(test_accuracy_hist)
                }
                socketio.emit("emit_train_page_display_train_data", data, room=user_room)
            ctx.update(percent, status)

        return callback

    def _task_name_for_user(username: str) -> str:
        return f'Train: universal evaluator ({username})'

    def _is_training_active(username: str | None = None):
        """Check if a training task for *username* is currently queued or running."""
        state = task_manager.get_state()
        all_tasks = ([state['active']] if state['active'] else []) + state['queued']
        if username:
            target = _task_name_for_user(username)
            return any(t and t.get('name') == target for t in all_tasks)
        return any(
            t and t.get('name', '').startswith('Train:')
            for t in all_tasks
        )

    @socketio.on("emit_train_page_get_training_status")
    def handle_emit_get_training_status(data=None):
        user = get_current_user()
        if user is None or not getattr(user, 'can_train_model', False):
            socketio.emit("emit_train_page_status", {"active": False, "forbidden": True}, room=request.sid)
            return
        socketio.emit("emit_train_page_status", {"active": _is_training_active(user.username)}, room=request.sid)

    # ───────────────────────────────────────────────────────────────────────────
    # emit_train_page_start_music_evaluator_training and
    # emit_train_page_start_image_evaluator_training have been removed.
    #
    # MusicEvaluator and ImageEvaluator (MLP on raw CLAP/SigLIP embeddings) are
    # no longer used for scoring.  All file types are now scored by the single
    # UniversalEvaluator via text descriptions + the embedding proxy.
    # The corresponding buttons have also been removed from train/page.html.
    # ───────────────────────────────────────────────────────────────────────────

    @socketio.on("emit_train_page_start_universal_evaluator_training")
    def handle_emit_start_universal_evaluator_training(data=None):
        user = get_current_user()
        if user is None or not getattr(user, 'can_train_model', False):
            return {"error": "Forbidden: training is not available for this account"}

        if _is_training_active(user.username):
            socketio.emit("emit_train_page_status", {"active": True}, room=request.sid)
            return

        user_paths = get_user_paths(user, app=app, create=True)
        user_room = f"user:{user.id}"
        username = user.username

        # Clone config and point memory_path + personal_models_path strictly at
        # this user's portable directory (project_config/users/<username>/).
        user_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        user_cfg.main.memory_path = user_paths.memory
        user_cfg.main.personal_models_path = user_paths.models

        max_steps = data.get('max_steps', None) if data else None
        time_budget_seconds = data.get('time_budget_seconds', None) if data else None

        def _task(ctx):
            hist_train, hist_test = [], []
            cb = _make_train_callback(ctx, hist_train, hist_test, user_room)
            socketio.emit("emit_train_page_status", {"active": True}, room=user_room)
            try:
                anagnorisis_core.ratings.training.train_universal_evaluator(
                    user_cfg, cb,
                    max_steps=max_steps,
                    time_budget_seconds=time_budget_seconds,
                )
            finally:
                socketio.emit("emit_train_page_status", {"active": False}, room=user_room)

        task_manager.submit(_task_name_for_user(username), _task)
        socketio.emit("emit_train_page_status", {"active": True}, room=user_room)