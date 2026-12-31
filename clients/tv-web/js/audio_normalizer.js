/**
 * audio_normalizer.js — Real-time universal loudness normalization (Web Audio API).
 *
 * Smooths out large loudness jumps between different videos and music tracks
 * using a noise-gated RMS adaptive gain stage followed by a soft-knee
 * DynamicsCompressorNode safety limiter (targeting roughly -16 LUFS).
 *
 * Server-transcoded HLS streams are already EBU R128 loudness-normalized by
 * FFmpeg (`loudnorm=I=-16:TP=-1.5:LRA=11`), so `setBypass(true)` puts the
 * client normalizer into clean unity pass-through to avoid double processing.
 */

const STORAGE_KEY = 'anag_audio_normalize';

export class AudioNormalizer {
  constructor() {
    this.ctx = null;
    this.enabled = this._loadEnabled();
    this.bypass = false;
    this._attached = new WeakMap(); // mediaEl -> { source, highpass, agcGain, compressor, analyser, ... }
    this._activeEntry = null;
    this._pendingEl = null;
    this._rafTimer = null;
  }

  _loadEnabled() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved === null ? true : saved === '1';
    } catch (_) {
      return true;
    }
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    try {
      localStorage.setItem(STORAGE_KEY, this.enabled ? '1' : '0');
    } catch (_) {}
    if (this.isActive() && this._pendingEl && !this._attached.has(this._pendingEl)) {
      this.attach(this._pendingEl);
      return;
    }
    this._applyRouting();
  }

  toggle() {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  /**
   * Temporarily bypass client leveling (e.g. when server FFmpeg `loudnorm`
   * already normalized an HLS stream).
   */
  setBypass(flag) {
    this.bypass = Boolean(flag);
    if (this.isActive() && this._pendingEl && !this._attached.has(this._pendingEl)) {
      this.attach(this._pendingEl);
      return;
    }
    this._applyRouting();
  }

  isActive() {
    return this.enabled && !this.bypass;
  }

  /**
   * Attach a <video> or <audio> element (must have `crossOrigin = 'anonymous'`
   * set before loading cross-origin media). Safe to call repeatedly.
   * Defers binding Web Audio if normalization is currently disabled/bypassed,
   * keeping native hardware audio routing untouched when not needed.
   */
  attach(mediaEl) {
    if (!mediaEl) return false;
    this._pendingEl = mediaEl;
    if (!this._attached.has(mediaEl) && !this.isActive()) {
      return false;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    try {
      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }

      let entry = this._attached.get(mediaEl);
      if (!entry) {
        const source = this.ctx.createMediaElementSource(mediaEl);

        // Gently remove inaudible DC/sub-30Hz rumble that would skew RMS estimates
        const highpass = this.ctx.createBiquadFilter();
        highpass.type = 'highpass';
        highpass.frequency.value = 30;

        const agcGain = this.ctx.createGain();
        agcGain.gain.value = 1.0;

        // Soft-knee safety limiter catches sudden loud bursts instantaneously
        const compressor = this.ctx.createDynamicsCompressor();
        compressor.threshold.value = -14;
        compressor.knee.value = 18;
        compressor.ratio.value = 4;
        compressor.attack.value = 0.005;
        compressor.release.value = 0.18;

        const analyser = this.ctx.createAnalyser();
        analyser.fftSize = 1024;
        const buf = new Float32Array(analyser.fftSize);

        // Connect full chain once; bypass simply resets agcGain=1 and routes direct
        entry = {
          mediaEl,
          source,
          highpass,
          agcGain,
          compressor,
          analyser,
          buf,
          currentGain: 1.0,
          mode: null,
        };
        this._attached.set(mediaEl, entry);
      }

      this._activeEntry = entry;
      this._connectEntry(entry);
      this._startLoop();
      return true;
    } catch (err) {
      // Never block playback if Web Audio is unavailable on a platform
      console.warn('[AudioNormalizer] Falling back to native playback:', err);
      return false;
    }
  }

  /** Reset adaptive gain to 1.0 when switching to a new track/video. */
  resetGain() {
    if (!this._activeEntry || !this.ctx) return;
    this._activeEntry.currentGain = 1.0;
    try {
      this._activeEntry.agcGain.gain.setTargetAtTime(1.0, this.ctx.currentTime, 0.05);
    } catch (_) {}
  }

  _connectEntry(entry) {
    if (!entry || !this.ctx) return;
    const wantActive = this.isActive();
    const targetMode = wantActive ? 'normalized' : 'bypass';
    if (entry.mode === targetMode) return;

    try { entry.source.disconnect(); } catch (_) {}
    try { entry.highpass.disconnect(); } catch (_) {}
    try { entry.analyser.disconnect(); } catch (_) {}
    try { entry.agcGain.disconnect(); } catch (_) {}
    try { entry.compressor.disconnect(); } catch (_) {}

    if (wantActive) {
      entry.source.connect(entry.highpass);
      entry.highpass.connect(entry.analyser);
      entry.analyser.connect(entry.agcGain);
      entry.agcGain.connect(entry.compressor);
      entry.compressor.connect(this.ctx.destination);
    } else {
      entry.currentGain = 1.0;
      entry.agcGain.gain.value = 1.0;
      entry.source.connect(this.ctx.destination);
    }
    entry.mode = targetMode;
  }

  _applyRouting() {
    if (this._activeEntry) {
      this._connectEntry(this._activeEntry);
    }
  }

  _startLoop() {
    if (this._rafTimer) return;
    // 10 Hz RMS loudness tracker: fast downward reaction on loud jumps,
    // gentle upward boost on quiet dialogue, frozen during silence (noise gate).
    const TARGET_RMS = 0.14;      // ~ -17 dBFS / -16 LUFS speech/media comfort level
    const NOISE_FLOOR = 0.008;    // ignore quiet room tone / silence so gain never pumps
    const MIN_GAIN = 0.25;        // up to -12 dB cut for very loud videos
    const MAX_GAIN = 3.2;         // up to +10 dB boost for very quiet videos

    this._rafTimer = setInterval(() => {
      const entry = this._activeEntry;
      if (!entry || !this.ctx || !this.isActive()) return;
      if (this.ctx.state === 'suspended' && !entry.mediaEl.paused) {
        this.ctx.resume().catch(() => {});
      }
      if (entry.mediaEl.paused || entry.mediaEl.ended) return;

      try {
        entry.analyser.getFloatTimeDomainData(entry.buf);
        let sumSq = 0;
        for (let i = 0; i < entry.buf.length; i++) {
          const v = entry.buf[i];
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / entry.buf.length);
        if (rms < NOISE_FLOOR) return; // Hold steady during pauses/silence

        const desired = Math.max(MIN_GAIN, Math.min(MAX_GAIN, TARGET_RMS / rms));
        // Attack quickly if audio suddenly jumps louder; release gently if quieter
        const alpha = desired < entry.currentGain ? 0.28 : 0.06;
        entry.currentGain += (desired - entry.currentGain) * alpha;
        entry.agcGain.gain.setTargetAtTime(entry.currentGain, this.ctx.currentTime, 0.08);
      } catch (_) {}
    }, 100);
  }
}
