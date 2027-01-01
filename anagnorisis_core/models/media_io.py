"""Small media plumbing shared by the descriptor and the embedder.

Both of them pull frames out of a video by asking ffmpeg for several images on
one pipe, because starting a process per frame costs more than the decoding
does. Audio longer than the embedder's 30-second window is sampled across the
full track (default 5 evenly-spaced 6-second clips joined with 100 ms
equal-power crossfades) so songs with long intros or preludes are represented
by the whole recording rather than only their opening 30 seconds.

Nothing here loads a model or imports torch, so it is safe to import from
anywhere.
"""

from __future__ import annotations

import json
import subprocess
from typing import List, Optional, Sequence

import numpy as np

# image2pipe writes PNGs end to end with nothing in between, so the file
# signature is the only boundary marker in the stream.
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'

EMBEDDER_AUDIO_SAMPLE_RATE = 16000


def split_png_stream(blob: bytes) -> List[bytes]:
    """Split concatenated PNGs into the individual files."""
    parts: List[bytes] = []
    start = blob.find(PNG_SIGNATURE)
    while start != -1:
        nxt = blob.find(PNG_SIGNATURE, start + len(PNG_SIGNATURE))
        parts.append(blob[start:nxt] if nxt != -1 else blob[start:])
        start = nxt
    return parts


def audio_segment_starts(
    total_s: float,
    n_segments: int,
    segment_duration_s: float,
) -> List[float]:
    """Start times (seconds) of evenly-spaced windows across an audio track.

    Skips a small margin at both ends (up to 5% of track length, capped at 15s)
    so silence, fade-ins, preludes, and fade-outs do not dominate the sample,
    while guaranteeing every window stays inside ``[0, total_s]``.
    """
    if total_s <= 0 or n_segments <= 0 or segment_duration_s <= 0:
        return []
    if n_segments == 1 or total_s <= segment_duration_s:
        return [max(0.0, (total_s - segment_duration_s) / 2.0)]

    max_margin = max(0.0, (total_s - segment_duration_s) / 2.0)
    margin = min(15.0, total_s * 0.05, max_margin)
    lo = margin
    hi = max(lo, total_s - segment_duration_s - margin)
    step = (hi - lo) / max(n_segments - 1, 1)
    return [lo + i * step for i in range(n_segments)]


def crossfade_audio_segments(
    segments: Sequence[np.ndarray],
    sr: int = EMBEDDER_AUDIO_SAMPLE_RATE,
    crossfade_ms: float = 100.0,
) -> np.ndarray:
    """Concatenate 1-D mono float32 segments with equal-power crossfades.

    Uses half-cosine / sine-quarter-wave fades so perceived loudness stays even
    across transitions and no digital click/pop enters the spectrogram.
    """
    valid = [np.asarray(seg, dtype=np.float32).ravel() for seg in segments if seg is not None and len(seg) > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    if len(valid) == 1:
        return valid[0].copy()

    fade_target = max(0, int(round(sr * (crossfade_ms / 1000.0))))
    if fade_target <= 0:
        return np.concatenate(valid).astype(np.float32, copy=False)

    out = valid[0].copy()
    for nxt in valid[1:]:
        n_fade = min(fade_target, len(out) // 4, len(nxt) // 4)
        if n_fade <= 1:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0.0, np.pi * 0.5, n_fade, dtype=np.float32)
        fade_out = np.cos(t)
        fade_in = np.sin(t)
        blended = out[-n_fade:] * fade_out + nxt[:n_fade] * fade_in
        out = np.concatenate([out[:-n_fade], blended, nxt[n_fade:]])
    return np.ascontiguousarray(out, dtype=np.float32)


def has_audio_stream(path: str) -> bool:
    """Return True if *path* contains at least one audio stream (fast ffprobe check)."""
    try:
        out = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'a:0',
             '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', path],
            capture_output=True,
            timeout=20,
        )
        return out.returncode == 0 and b'audio' in (out.stdout or b'').lower()
    except Exception:
        return False


def probe_audio_duration(path: str) -> Optional[float]:
    """Return audio duration in seconds via ffprobe (fast), falling back to librosa."""
    try:
        out = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'json', path],
            capture_output=True,
            timeout=30,
        )
        if out.returncode == 0 and out.stdout:
            value = json.loads(out.stdout).get('format', {}).get('duration')
            if value is not None:
                duration = float(value)
                if duration > 0:
                    return duration
    except Exception:
        pass

    try:
        import librosa
        duration = float(librosa.get_duration(path=path))
        if duration > 0:
            return duration
    except Exception:
        pass
    return None


def load_audio_segment(
    path: str,
    start_s: float = 0.0,
    duration_s: float = 30.0,
    sr: int = EMBEDDER_AUDIO_SAMPLE_RATE,
    *,
    allow_librosa_fallback: bool = True,
) -> Optional[np.ndarray]:
    """Decode one mono float32 window via fast ffmpeg seeking, with optional librosa fallback."""
    cmd = [
        'ffmpeg', '-nostdin', '-loglevel', 'error', '-hide_banner',
        '-ss', f'{max(0.0, float(start_s)):.3f}',
        '-t', f'{max(0.01, float(duration_s)):.3f}',
        '-i', path,
        '-vn', '-ac', '1', '-ar', str(int(sr)),
        '-f', 'f32le', 'pipe:1',
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
        if proc.returncode == 0 and proc.stdout:
            # Ensure buffer byte length is a multiple of 4 bytes (float32)
            usable = len(proc.stdout) - (len(proc.stdout) % 4)
            if usable > 0:
                arr = np.frombuffer(proc.stdout[:usable], dtype='<f4').copy()
                if arr.size > 0:
                    return arr
    except Exception:
        pass

    if not allow_librosa_fallback:
        return None

    try:
        import librosa
        audio, _ = librosa.load(
            path,
            sr=sr,
            mono=True,
            offset=max(0.0, float(start_s)),
            duration=max(0.01, float(duration_s)),
        )
        if audio.size > 0:
            return np.asarray(audio, dtype=np.float32).ravel()
    except Exception:
        pass
    return None


def sample_audio_for_embedding(
    path: str,
    *,
    max_seconds: float = 30.0,
    n_segments: int = 5,
    crossfade_ms: float = 100.0,
    sr: int = EMBEDDER_AUDIO_SAMPLE_RATE,
    allow_librosa_fallback: bool = True,
) -> Optional[np.ndarray]:
    """Prepare a 16 kHz mono float32 waveform representing the full audio file.

    * Tracks up to *max_seconds* (30s) are decoded whole with no stitching.
    * Longer tracks are sampled as *n_segments* evenly-spaced windows (default
      5 x 6s) across the recording and joined with *crossfade_ms* (100 ms)
      equal-power crossfades so the embedder hears the whole track within its
      30-second Whisper window instead of only the opening intro.
    """
    max_seconds = float(max_seconds or 30.0)
    n_segments = int(n_segments or 1)
    crossfade_ms = float(crossfade_ms if crossfade_ms is not None else 100.0)
    max_samples = int(round(max_seconds * sr))

    total_s = probe_audio_duration(path)
    if total_s is None or total_s <= max_seconds or n_segments <= 1:
        clip = load_audio_segment(
            path,
            start_s=0.0,
            duration_s=max_seconds,
            sr=sr,
            allow_librosa_fallback=allow_librosa_fallback,
        )
        if clip is None or clip.size == 0:
            return None
        return clip[:max_samples]

    seg_dur = max_seconds / n_segments
    starts = audio_segment_starts(total_s, n_segments, seg_dur)
    segments = []
    for start_s in starts:
        seg = load_audio_segment(
            path,
            start_s=start_s,
            duration_s=seg_dur,
            sr=sr,
            allow_librosa_fallback=allow_librosa_fallback,
        )
        if seg is not None and seg.size > 0:
            segments.append(seg)

    if not segments:
        return None

    stitched = crossfade_audio_segments(segments, sr=sr, crossfade_ms=crossfade_ms)
    if stitched.size == 0:
        return None
    return stitched[:max_samples]
