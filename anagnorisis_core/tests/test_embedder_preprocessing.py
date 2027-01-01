"""Fast tests for shared GPU/CPU embedder preprocessing and audio sampling.

Covers:
  - Input caps applied to QueryEmbedder (same as the GPU worker), skipped in
    text-only query_modality, and applied once per load.
  - Shared _MediaPreprocessor used by both GPU and CPU paths: non-square images
    are rescaled (never cropped) to video_frame_max_size; plain text strings
    are left untouched.
  - Stitched 5 x 6s audio sampling with 100 ms equal-power crossfades for
    tracks longer than 30s (short tracks stay untouched).
  - Audio-only content cache version bump leaves image/video/text keys stable.
"""
import os
import sys
import types
import wave

import numpy as np
import pytest
from omegaconf import OmegaConf

import anagnorisis_core.models.embedder as embedder
from anagnorisis_core.models.media_io import (
    EMBEDDER_AUDIO_SAMPLE_RATE,
    audio_segment_starts,
    crossfade_audio_segments,
    sample_audio_for_embedding,
)
from anagnorisis_core.search.content_cache import (
    CONTENT_ALGORITHM_VERSION,
    content_algorithm_version,
)


def _write_mono_wav(path, samples: np.ndarray, sr: int = EMBEDDER_AUDIO_SAMPLE_RATE):
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


class _FakeSentenceTransformer:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.eval_called = False
        self.processor = None
        self.seen_inputs = []

    def eval(self):
        self.eval_called = True
        return self

    def encode_query(self, item, truncate_dim=None):
        self.seen_inputs.append(item)
        return [0.25] * 8

    def encode_document(self, item, truncate_dim=None):
        self.seen_inputs.append(item)
        return [0.25] * 8


class _CapsRecorder:
    def __init__(self):
        self.audio = []
        self.visual = []

    def audio_decode(self, seconds=30.0):
        self.audio.append(seconds)

    def visual_pixels(self, model, max_side=512):
        self.visual.append((model, max_side))


@pytest.fixture()
def cfg(tmp_path):
    return OmegaConf.create({
        'embedder': {
            'model_name': 'test/model',
            'audio_seconds': 30.0,
            'audio_segments': 5,
            'audio_crossfade_ms': 100.0,
            'video_frame_max_size': 512,
            'embedding_dimension': 8,
            'query_modality': 'omni',
        },
        'main': {'embedding_models_path': str(tmp_path / 'models')},
    })


@pytest.fixture()
def fake_model_env(monkeypatch, cfg):
    local_path = os.path.join(
        cfg.main.embedding_models_path,
        cfg.embedder.model_name.replace('/', '__'),
    )
    os.makedirs(local_path, exist_ok=True)
    with open(os.path.join(local_path, 'config.json'), 'w') as fh:
        fh.write('{}')

    st_module = types.ModuleType('sentence_transformers')
    st_module.SentenceTransformer = _FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, 'sentence_transformers', st_module)

    caps = _CapsRecorder()
    monkeypatch.setattr(embedder, '_block_url_fetching', lambda: None)
    monkeypatch.setattr(embedder, '_cap_audio_decode', caps.audio_decode)
    monkeypatch.setattr(embedder, '_cap_visual_pixels', caps.visual_pixels)
    return caps


class TestAudioSamplingAndCrossfade:
    def test_segment_starts_cover_track_with_margins(self):
        starts = audio_segment_starts(total_s=210.0, n_segments=5, segment_duration_s=6.0)
        assert len(starts) == 5
        assert starts[0] == pytest.approx(10.5)
        assert starts[-1] == pytest.approx(193.5)
        assert starts == sorted(starts)
        assert all(0.0 <= s and s + 6.0 <= 210.0 for s in starts)

    def test_crossfade_audio_segments_length_and_smoothness(self):
        sr = 16000
        # 5 segments of 6s with 100 ms crossfade -> 30s - 0.4s = 29.6s
        segs = [np.full(6 * sr, 0.5, dtype=np.float32) for _ in range(5)]
        out = crossfade_audio_segments(segs, sr=sr, crossfade_ms=100.0)
        expected_len = 5 * 6 * sr - 4 * int(round(sr * 0.1))
        assert out.dtype == np.float32
        assert out.ndim == 1
        assert len(out) == expected_len
        # Equal-power crossfade of identical +0.5 levels stays smooth (no zero dip or spike)
        assert float(np.min(out)) >= 0.49
        assert float(np.max(out)) <= 0.72

    def test_short_audio_is_not_stitched(self, tmp_path):
        sr = EMBEDDER_AUDIO_SAMPLE_RATE
        t = np.arange(sr * 4, dtype=np.float32) / sr
        wav = tmp_path / 'short.wav'
        _write_mono_wav(wav, 0.4 * np.sin(2.0 * np.pi * 440.0 * t), sr=sr)

        out = sample_audio_for_embedding(str(wav), max_seconds=30.0, n_segments=5, crossfade_ms=100.0)
        assert out is not None
        assert out.dtype == np.float32
        assert abs(len(out) - 4 * sr) <= sr * 0.05

    def test_long_audio_samples_five_windows_across_entire_track(self, tmp_path):
        """A 60s track whose first 30s is silent and second 30s has a tone must
        carry energy from the second half in the stitched 5 x 6s output."""
        sr = EMBEDDER_AUDIO_SAMPLE_RATE
        first_half = np.zeros(30 * sr, dtype=np.float32)
        t = np.arange(30 * sr, dtype=np.float32) / sr
        second_half = 0.6 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        wav = tmp_path / 'long_intro.wav'
        _write_mono_wav(wav, np.concatenate([first_half, second_half]), sr=sr)

        out = sample_audio_for_embedding(str(wav), max_seconds=30.0, n_segments=5, crossfade_ms=100.0)
        assert out is not None
        assert out.dtype == np.float32
        assert len(out) <= 30 * sr
        assert len(out) >= int(29.0 * sr)
        # First segment sits in the silent intro; later segments come from the loud body
        assert float(np.sqrt(np.mean(out[:4 * sr] ** 2))) < 0.02
        assert float(np.sqrt(np.mean(out[-4 * sr:] ** 2))) > 0.25


class TestQueryEmbedderCapsAndSharedPreprocessing:
    def test_query_tower_applies_caps_once(self, cfg, fake_model_env):
        query = embedder.QueryEmbedder(cfg)
        assert query._ensure_loaded() is True
        assert query._ensure_loaded() is True

        assert fake_model_env.audio == [30.0]
        assert fake_model_env.visual == [(query._model, 512)]

    def test_text_only_query_modality_skips_media_caps(self, cfg, fake_model_env):
        cfg.embedder.query_modality = 'text'
        query = embedder.QueryEmbedder(cfg)
        assert query._ensure_loaded() is True

        assert fake_model_env.audio == []
        assert fake_model_env.visual == []

    def test_query_and_worker_preprocess_image_identically_without_cropping(
        self, cfg, fake_model_env, tmp_path
    ):
        from PIL import Image

        img_path = tmp_path / 'wide.png'
        Image.new('RGB', (1000, 500), color=(40, 120, 200)).save(img_path)

        query = embedder.QueryEmbedder(cfg)
        vec = query.embed_query_file(str(img_path))
        assert vec is not None
        assert len(query._model.seen_inputs) == 1
        cpu_img = query._model.seen_inputs[0]
        assert isinstance(cpu_img, Image.Image)
        # Aspect ratio 2:1 preserved at 512px long side (rescaled, never cropped)
        assert cpu_img.size == (512, 256)

        worker_img = embedder._MediaPreprocessor(cfg).prepare(str(img_path))
        assert isinstance(worker_img, Image.Image)
        assert worker_img.size == cpu_img.size

    def test_query_preprocesses_audio_into_waveform_and_leaves_text_alone(
        self, cfg, fake_model_env, tmp_path
    ):
        sr = EMBEDDER_AUDIO_SAMPLE_RATE
        wav = tmp_path / 'sample.wav'
        _write_mono_wav(wav, np.zeros(2 * sr, dtype=np.float32), sr=sr)

        query = embedder.QueryEmbedder(cfg)
        assert query.embed_query("calm jazz piano") is not None
        assert query._model.seen_inputs[-1] == "calm jazz piano"

        assert query.embed_query_file(str(wav)) is not None
        seen_audio = query._model.seen_inputs[-1]
        assert isinstance(seen_audio, np.ndarray)
        assert seen_audio.ndim == 1
        assert seen_audio.dtype == np.float32


    def test_video_fuses_audio_and_frames_when_soundtrack_present(
        self, cfg, fake_model_env, monkeypatch, tmp_path
    ):
        vid = tmp_path / 'clip.mp4'
        vid.write_bytes(b'fake-mp4')

        fake_frames = np.zeros((4, 64, 64, 3), dtype=np.uint8)
        fake_audio = np.zeros(16000, dtype=np.float32)

        pre = embedder._MediaPreprocessor(cfg)
        monkeypatch.setattr(pre, 'sample_video_frames', lambda _p: fake_frames)
        monkeypatch.setattr(pre, 'sample_video_audio', lambda _p: fake_audio)
        prepared = pre.prepare(str(vid))
        assert isinstance(prepared, tuple) and len(prepared) == 2
        assert prepared[0] is fake_audio
        assert prepared[1] is fake_frames

        # Silent videos (no audio stream) return visual frames cleanly
        monkeypatch.setattr(pre, 'sample_video_audio', lambda _p: None)
        assert pre.prepare(str(vid)) is fake_frames

        # Disabling video_include_audio skips audio fusion
        cfg.embedder.video_include_audio = False
        monkeypatch.setattr(pre, 'sample_video_audio', lambda _p: fake_audio)
        assert pre.prepare(str(vid)) is fake_frames


def test_audio_and_video_cache_versions_isolated_from_images_and_text():
    assert content_algorithm_version('audio') != CONTENT_ALGORITHM_VERSION
    assert content_algorithm_version('videos') != CONTENT_ALGORITHM_VERSION
    assert content_algorithm_version('images') == CONTENT_ALGORITHM_VERSION
    assert content_algorithm_version('text') == CONTENT_ALGORITHM_VERSION
