"""Tier 2 — GPU ML model tests (opt-in: ``pytest -m gpu -v``).

These tests exercise the real neural models inside their worker subprocesses
using the small sample media files checked into this repository and any model
weights already present in ``./models/`` (downloading only if missing):

  1. ``OmniEmbedder`` + CPU ``QueryEmbedder``:
     - Embeds real image, audio, video, and text fixtures.
     - Verifies dimension, finiteness, and basic semantic ordering.
     - Verifies the CPU query tower matches the GPU worker (cosine > 0.99),
       which is critical because search embeds queries on CPU while indexing
       embeds files on GPU.
  2. ``OmniDescriptor`` (Gemma 4):
     - Describes real image, audio, video, and text fixtures.
     - Verifies non-empty descriptions and checks ``looks_like_a_refusal()``
       does not trigger.
  3. ``UniversalEvaluator``:
     - Runs ``predict()``, a 3-epoch ``train_full()`` loop into ``tmp_path``,
       verifies progress callbacks, checkpoint saving, ``.hash`` mirroring,
       and transparent subprocess reload after ``unload()``.

Each test class unloads its worker subprocess in fixture teardown so models do
not compete for VRAM on 8 GB cards.
"""
import os
import numpy as np
import pytest

from anagnorisis_core.config import load_config
from anagnorisis_core.models.descriptor import OmniDescriptor, looks_like_a_refusal
from anagnorisis_core.models.embedder import OmniEmbedder, QueryEmbedder
from anagnorisis_core.models.universal_evaluator import UniversalEvaluator

pytestmark = pytest.mark.gpu

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(REPO_ROOT, 'models')

# Checked-in sample fixtures (small, self-contained, never touches user media)
SAMPLE_IMAGE_CAT = os.path.join(REPO_ROOT, 'modules', 'images', 'engine_test_data', 'cat.jpeg')
SAMPLE_TEXT_RECIPES = os.path.join(REPO_ROOT, 'modules', 'text', 'engine_test_data', 'italian_recipes.txt')
SAMPLE_DESC_IMAGE = os.path.join(REPO_ROOT, 'src', 'omnidescriptor_test_data', 'test_image.jpg')
SAMPLE_DESC_AUDIO = os.path.join(REPO_ROOT, 'src', 'omnidescriptor_test_data', 'test_audio.mp3')
SAMPLE_DESC_VIDEO = os.path.join(REPO_ROOT, 'src', 'omnidescriptor_test_data', 'test_video.mp4')


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denom > 0.0, "Zero-norm vector encountered when computing cosine similarity"
    return float(np.dot(a, b) / denom)


def _load_gpu_cfg(tmp_dir: str):
    """Build an isolated config using tmp_dir for cache/memory and ./models for weights."""
    return load_config(
        config_paths=[os.path.join(REPO_ROOT, 'config.yaml')],
        project_config_path=tmp_dir,
        models_path=MODELS_DIR,
        use_user_config=False,
    )


def test_cuda_is_available():
    """Fail loudly if the test container cannot see a GPU."""
    import torch
    assert torch.cuda.is_available(), (
        "CUDA is not available in this environment. Run Tier 2 GPU tests inside "
        "the Docker test container on a machine with NVIDIA Container Toolkit."
    )


class TestOmniEmbedderGPU:
    """Real GPU embedding checks + CPU/GPU vector-space agreement."""

    @pytest.fixture(scope='class')
    @classmethod
    def embedder_and_cfg(cls, tmp_path_factory):
        tmp_dir = str(tmp_path_factory.mktemp('gpu_embedder'))
        cfg = _load_gpu_cfg(tmp_dir)

        # Start from a clean singleton so settings from any earlier test cannot leak in
        if OmniEmbedder._instance is not None:
            OmniEmbedder._instance.unload()
            OmniEmbedder._instance._shutdown_event.set()
            OmniEmbedder._instance = None

        emb = OmniEmbedder(cfg)
        try:
            emb.initiate(cfg.main.embedding_models_path)
            yield emb, cfg
        finally:
            # Always release GPU memory before OmniDescriptor loads next
            emb.unload()
            emb._shutdown_event.set()
            OmniEmbedder._instance = None

    def test_embeds_all_modalities_with_valid_vectors(self, embedder_and_cfg):
        emb, cfg = embedder_and_cfg
        expected_dim = int(cfg.embedder.embedding_dimension)

        assert emb.model_hash, "OmniEmbedder.model_hash should be populated after initiate()"
        assert emb.embedding_dim == expected_dim

        # Image, audio, and video via embed_file()
        img_vec = emb.embed_file(SAMPLE_IMAGE_CAT)
        aud_vec = emb.embed_file(SAMPLE_DESC_AUDIO)
        vid_vec = emb.embed_file(SAMPLE_DESC_VIDEO)

        for label, vec in (('image', img_vec), ('audio', aud_vec), ('video', vid_vec)):
            assert isinstance(vec, np.ndarray), f"{label} embedding is not a numpy array"
            assert vec.shape == (expected_dim,), f"{label} expected shape ({expected_dim},), got {vec.shape}"
            assert np.isfinite(vec).all(), f"{label} embedding contains non-finite values"
            assert np.linalg.norm(vec) > 0.1, f"{label} embedding norm is suspiciously close to zero"

        # Text via embed_long_text() returns [n_chunks, D]
        with open(SAMPLE_TEXT_RECIPES, 'r', encoding='utf-8') as fh:
            text_content = fh.read()
        txt_vecs = emb.embed_long_text(text_content)
        assert isinstance(txt_vecs, np.ndarray)
        assert txt_vecs.ndim == 2 and txt_vecs.shape[0] >= 1 and txt_vecs.shape[1] == expected_dim
        assert np.isfinite(txt_vecs).all()
        assert np.linalg.norm(txt_vecs[0]) > 0.1

        # Cross-modal semantic sanity check: cat photo should match a cat query better than an unrelated topic
        cat_query = emb.embed_query("a photograph of a cat")
        unrelated_query = emb.embed_query("quantum mechanics differential equations")
        assert _cosine_similarity(img_vec, cat_query) > _cosine_similarity(img_vec, unrelated_query)

    def test_cpu_query_embedder_matches_gpu_worker(self, embedder_and_cfg):
        """CPU search queries and GPU indexed vectors must live in the exact same space."""
        emb, cfg = embedder_and_cfg
        expected_dim = int(cfg.embedder.embedding_dimension)

        phrase = "a cute cat sitting on a soft blanket"
        gpu_query_vec = emb.embed_query(phrase)

        QueryEmbedder._instance = None
        cpu_query = QueryEmbedder.get_instance(cfg)
        try:
            cpu_query_vec = cpu_query.embed_query(phrase)
            assert cpu_query_vec is not None, "QueryEmbedder returned None (model missing on disk?)"
            assert cpu_query_vec.shape == (expected_dim,)
            assert np.isfinite(cpu_query_vec).all()

            similarity = _cosine_similarity(gpu_query_vec, cpu_query_vec)
            assert similarity > 0.99, (
                f"CPU QueryEmbedder diverged from GPU OmniEmbedder (cosine={similarity:.4f}); "
                "semantic search would silently rank results inaccurately."
            )

            # In default 'omni' query_modality, searching by image, audio, or video
            # on CPU must produce vectors in the exact same space as the GPU worker.
            if cpu_query.modality != 'text':
                for label, sample_path in (
                    ('image', SAMPLE_IMAGE_CAT),
                    ('audio', SAMPLE_DESC_AUDIO),
                    ('video', SAMPLE_DESC_VIDEO),
                ):
                    gpu_media_vec = emb.embed_query(sample_path)
                    cpu_media_vec = cpu_query.embed_query_file(sample_path)
                    assert cpu_media_vec is not None, f"CPU QueryEmbedder returned None for {label}"
                    assert cpu_media_vec.shape == (expected_dim,)
                    assert np.isfinite(cpu_media_vec).all()
                    media_sim = _cosine_similarity(gpu_media_vec, cpu_media_vec)
                    assert media_sim > 0.99, (
                        f"CPU QueryEmbedder diverged from GPU worker on {label} "
                        f"(cosine={media_sim:.4f})"
                    )
        finally:
            cpu_query.unload()
            QueryEmbedder._instance = None


class TestOmniDescriptorGPU:
    """Real GPU multimodal description checks (Gemma 4)."""

    @pytest.fixture(scope='class')
    @classmethod
    def descriptor(cls, tmp_path_factory):
        tmp_dir = str(tmp_path_factory.mktemp('gpu_descriptor'))
        cfg = _load_gpu_cfg(tmp_dir)

        if OmniDescriptor._instance is not None:
            OmniDescriptor._instance.unload()
            OmniDescriptor._instance._shutdown_event.set()
            OmniDescriptor._instance = None

        desc = OmniDescriptor(cfg)
        try:
            desc.initiate(cfg.main.embedding_models_path)
            yield desc
        finally:
            # Always release GPU memory before UniversalEvaluator runs next
            desc.unload()
            desc._shutdown_event.set()
            OmniDescriptor._instance = None

    def test_describe_image(self, descriptor):
        assert descriptor.model_hash, "OmniDescriptor.model_hash should be set after initiate()"
        text = descriptor.describe_image(SAMPLE_DESC_IMAGE)
        assert isinstance(text, str) and len(text.strip()) >= 20
        assert not looks_like_a_refusal(text), f"Image description looked like a refusal: {text!r}"

    def test_describe_audio_single_window(self, descriptor):
        # Use n_samples=1 to keep test runtime short while exercising the real
        # 30s audio-window padding + Gemma 4 audio encoder path.
        text = descriptor.describe_audio_sampled(SAMPLE_DESC_AUDIO, n_samples=1)
        assert isinstance(text, str) and len(text.strip()) >= 20
        assert not looks_like_a_refusal(text), f"Audio description looked like a refusal: {text!r}"

    def test_describe_video_single_window(self, descriptor):
        # Single window exercises real ffmpeg frame + audio extraction and multimodal generation.
        text = descriptor.describe_video_sampled(SAMPLE_DESC_VIDEO, n_samples=1)
        assert isinstance(text, str) and len(text.strip()) >= 20
        assert not looks_like_a_refusal(text), f"Video description looked like a refusal: {text!r}"

    def test_describe_text(self, descriptor):
        with open(SAMPLE_TEXT_RECIPES, 'r', encoding='utf-8') as fh:
            snippet = fh.read()[:1500]
        text = descriptor.describe_text(snippet)
        assert isinstance(text, str) and len(text.strip()) >= 20
        assert not looks_like_a_refusal(text), f"Text description looked like a refusal: {text!r}"


class TestUniversalEvaluatorGPU:
    """Real GPU evaluator prediction, short training loop, and checkpoint reload."""

    @pytest.fixture(scope='class')
    @classmethod
    def evaluator(cls):
        if UniversalEvaluator._instance is not None:
            UniversalEvaluator._instance.unload()
            UniversalEvaluator._instance._shutdown_event.set()
            UniversalEvaluator._instance = None

        ev = UniversalEvaluator()
        try:
            yield ev
        finally:
            ev.unload()
            ev._shutdown_event.set()
            UniversalEvaluator._instance = None

    def test_predict_train_and_reload_roundtrip(self, evaluator, tmp_path):
        rng = np.random.default_rng(42)
        X_dummy = [rng.standard_normal((3, 1024)).astype(np.float32) for _ in range(5)]
        y_dummy = [5.0, 7.0, 3.0, 8.0, 2.0]

        # 1. Predict on random weights (verifies subprocess IPC + forward pass)
        preds = evaluator.predict(X_dummy)
        assert isinstance(preds, np.ndarray) and preds.shape == (5,)
        assert np.isfinite(preds).all()

        # 2. Short 3-epoch training run into an isolated temp directory
        save_path = str(tmp_path / 'universal_evaluator_test.pt')
        progress_log = []

        result = evaluator.train_full(
            X_dummy, y_dummy, X_dummy, y_dummy,
            sample_weights=None,
            total_epochs=3,
            batch_size=4,
            time_budget_seconds=None,
            model_save_path=save_path,
            progress_callback=progress_log.append,
        )

        assert 'best_epoch' in result
        assert len(progress_log) == 4, (
            f"Expected 4 progress callbacks (1 initial_eval + 3 epochs), got {len(progress_log)}"
        )
        assert os.path.isfile(save_path), "Checkpoint .pt file was not written"
        assert evaluator.hash is not None, "evaluator.hash was not mirrored after train_full()"
        saved_hash = evaluator.hash

        # 3. Unload worker and verify transparent restart reloads the saved checkpoint
        evaluator.unload()
        preds_after_reload = evaluator.predict(X_dummy)
        assert isinstance(preds_after_reload, np.ndarray) and preds_after_reload.shape == (5,)
        assert np.isfinite(preds_after_reload).all()
        assert evaluator.hash == saved_hash
