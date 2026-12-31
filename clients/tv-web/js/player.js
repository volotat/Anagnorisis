/**
 * player.js — Unified Full-Screen TV Media Player & Reader.
 *
 * Handles:
 *   - Local Videos (Direct Play MP4/WebM + automatic HLS transcode fallback via
 *     /api/v1/media/hls/start, plus optional Samsung Tizen AVPlay hardware bridge)
 *   - YouTube module videos (/api/v1/media/youtube/stream with quality selector)
 *   - Music tracks (full-screen player + persistent background mini-bar + play-rate tracking)
 *   - Images (full-screen viewer + remote slideshow mode)
 *   - Text & WebSearch articles (10-foot dark Markdown reader with D-pad scroll)
 *
 * Every mode includes remote-friendly 0-10 rating controls and queue navigation.
 */
import { iconSvg } from './icons.js';
import { AudioNormalizer } from './audio_normalizer.js';
import { REMOTE_KEYS } from './spatial_nav.js';

const YOUTUBE_QUALITIES = ['1080', '720', '480', 'best'];

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const total = Math.floor(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }
  return `${m}:${String(s).padStart(2, '0')}`;
}

export class TvPlayer {
  constructor({ api, nav, onToast, onRated, onFindSimilar }) {
    this.api = api;
    this.nav = nav;
    this.onToast = onToast;
    this.onRated = onRated;
    this.onFindSimilar = onFindSimilar;

    this.appShell = document.getElementById('app-shell');
    this.overlay = document.getElementById('player-overlay');
    this.videoEl = document.getElementById('tv-video');
    this.audioEl = document.getElementById('tv-audio');
    this.normalizer = new AudioNormalizer();
    this.avplaySurface = document.getElementById('tv-avplay-surface');
    this.photoStage = document.getElementById('tv-photo-stage');
    this.photoImg = document.getElementById('tv-photo-img');
    this.musicStage = document.getElementById('tv-music-stage');
    this.musicArtIcon = document.getElementById('music-art-icon');
    this.musicNowTitle = document.getElementById('music-now-title');
    this.musicNowSubtitle = document.getElementById('music-now-subtitle');
    this.readerStage = document.getElementById('tv-reader-stage');
    this.readerTitle = document.getElementById('reader-title');
    this.readerSubtitle = document.getElementById('reader-subtitle');
    this.readerBody = document.getElementById('reader-body');
    this.readerRatingModal = document.getElementById('reader-rating-modal');
    this.readerRatingButtons = document.getElementById('reader-rating-buttons');

    this.spinner = document.getElementById('player-spinner');
    this.spinnerText = document.getElementById('player-spinner-text');
    this.hud = document.getElementById('player-hud');
    this.hudTitle = document.getElementById('hud-title');
    this.hudSubtitle = document.getElementById('hud-subtitle');
    this.hudBadges = document.getElementById('hud-badge-area');
    this.hudProgressWrap = document.getElementById('hud-progress-wrap');
    this.hudTimeCur = document.getElementById('hud-time-current');
    this.hudTimeTot = document.getElementById('hud-time-total');
    this.hudProgressTrack = document.getElementById('hud-progress-track');
    this.hudProgressFill = document.getElementById('hud-progress-fill');
    this.hudRatingButtons = document.getElementById('hud-rating-buttons');
    this.hudUpNextWrap = document.getElementById('hud-upnext-wrap');
    this.hudUpNextList = document.getElementById('hud-upnext-list');

    this.btnPrev = document.getElementById('hud-btn-prev');
    this.btnRew = document.getElementById('hud-btn-rew');
    this.btnPlay = document.getElementById('hud-btn-play');
    this.btnFwd = document.getElementById('hud-btn-fwd');
    this.btnNext = document.getElementById('hud-btn-next');
    this.btnSlideshow = document.getElementById('hud-btn-slideshow');
    this.btnQuality = document.getElementById('hud-btn-quality');
    this.btnNormalize = document.getElementById('hud-btn-normalize');
    this.btnSimilar = document.getElementById('hud-btn-similar');
    this.btnBackground = document.getElementById('hud-btn-background');
    this.btnClose = document.getElementById('hud-btn-close');

    // Persistent background music bar
    this.miniBar = document.getElementById('music-mini-bar');
    this.miniTitle = document.getElementById('mini-track-title');
    this.miniOpenBtn = document.getElementById('mini-open-player');
    this.miniPrevBtn = document.getElementById('mini-prev');
    this.miniPlayBtn = document.getElementById('mini-play-pause');
    this.miniNextBtn = document.getElementById('mini-next');
    this.miniStopBtn = document.getElementById('mini-stop');

    this.musicArtIcon.innerHTML = iconSvg('music', 64);
    this.miniPrevBtn.innerHTML = iconSvg('prev', 20);
    this.miniPlayBtn.innerHTML = iconSvg('pause', 20);
    this.miniNextBtn.innerHTML = iconSvg('next', 20);
    this.miniStopBtn.innerHTML = iconSvg('stop', 18);

    // State
    this.isOpen = false;
    this.mode = null; // 'video' | 'youtube' | 'audio' | 'image' | 'reader'
    this.queue = [];
    this.index = 0;
    this.currentItem = null;
    this.hlsInstance = null;
    this.activeHlsStreamId = null;
    this.usingAvPlay = false;
    this.avPlayPaused = false;
    this.youtubeQuality = '1080';
    this.hudTimer = null;
    this.hudHideCleanupTimer = null;
    this.slideshowTimer = null;
    this.readerFontPx = 22;
    this.bgMusicActive = false;
    this.bgMusicQueue = [];
    this.bgMusicIndex = 0;
    this.lastReturnFocusEl = null;
    this._playToken = 0;

    this._bindControls();
  }

  _bindControls() {
    this.btnPrev.addEventListener('click', () => this.step(-1));
    this.btnNext.addEventListener('click', () => this.step(1));
    this.btnRew.addEventListener('click', () => this.seekRelative(-15));
    this.btnFwd.addEventListener('click', () => this.seekRelative(15));
    this.btnPlay.addEventListener('click', () => this.togglePlayPause());
    this.btnClose.addEventListener('click', () => this.close());
    this.btnSlideshow.addEventListener('click', () => this.toggleSlideshow());
    this.btnQuality.addEventListener('click', () => this.cycleYoutubeQuality());
    if (this.btnNormalize) {
      this.btnNormalize.addEventListener('click', () => {
        const on = this.normalizer.toggle();
        this._syncNormalizeButton();
        this.onToast(`Audio Loudness Normalization: ${on ? 'On' : 'Off'}`);
        this.showHud();
      });
    }
    this.btnBackground.addEventListener('click', () => this.minimizeMusicToBackground());
    this.btnSimilar.addEventListener('click', () => {
      if (this.currentItem && this.onFindSimilar) {
        const item = this.currentItem;
        this.close();
        this.onFindSimilar(item);
      }
    });

    // Clickable seek bar for mouse/browser users
    this.hudProgressTrack.addEventListener('click', (e) => {
      const media = this._activeMediaEl();
      if (!media || !Number.isFinite(media.duration) || media.duration <= 0) return;
      const rect = this.hudProgressTrack.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      media.currentTime = ratio * media.duration;
      this.showHud();
    });

    // Video events
    this.videoEl.addEventListener('timeupdate', () => this._syncProgress());
    this.videoEl.addEventListener('play', () => {
      this._updatePlayButton(false);
      // Schedule HUD fade once playback actually begins (even if buffering/HLS
      // took longer than the initial open timeout), without popping HUD back up
      // if it is already hidden.
      if (this.isOpen && (this.mode === 'video' || this.mode === 'youtube') && !this._isHudHidden()) {
        this.showHud(true, 2200);
      }
    });
    this.videoEl.addEventListener('playing', () => {
      this._updatePlayButton(false);
      if (this.isOpen && (this.mode === 'video' || this.mode === 'youtube') && !this._isHudHidden()) {
        this.showHud(true, 2000);
      }
    });
    this.videoEl.addEventListener('pause', () => {
      this._updatePlayButton(true);
      if (this.isOpen && (this.mode === 'video' || this.mode === 'youtube')) {
        this.showHud(false);
      }
    });
    this.videoEl.addEventListener('ended', () => {
      if (this.isOpen && (this.mode === 'video' || this.mode === 'youtube')) {
        if (this.index < this.queue.length - 1) {
          this.step(1);
        } else {
          this.showHud(false);
        }
      }
    });

    // Audio events (works both fullscreen and in background mini-bar)
    this.audioEl.addEventListener('timeupdate', () => {
      if (this.isOpen && this.mode === 'audio') this._syncProgress();
    });
    this.audioEl.addEventListener('play', () => {
      this._updatePlayButton(false);
      this.miniPlayBtn.innerHTML = iconSvg('pause', 20);
    });
    this.audioEl.addEventListener('pause', () => {
      this._updatePlayButton(true);
      this.miniPlayBtn.innerHTML = iconSvg('play', 20);
    });
    this.audioEl.addEventListener('ended', () => {
      this._reportMusicPlayRate(1.0);
      if (this.isOpen && this.mode === 'audio') {
        if (this.index < this.queue.length - 1) this.step(1);
      } else if (this.bgMusicActive) {
        if (this.bgMusicIndex < this.bgMusicQueue.length - 1) {
          this.bgMusicIndex += 1;
          this._startAudioItem(this.bgMusicQueue[this.bgMusicIndex]);
        }
      }
    });

    // Background music mini-bar buttons
    this.miniOpenBtn.addEventListener('click', () => {
      if (this.bgMusicActive && this.bgMusicQueue.length) {
        this.open(this.bgMusicQueue, this.bgMusicIndex, { resumeExistingAudio: true });
      }
    });
    this.miniPrevBtn.addEventListener('click', () => {
      if (this.bgMusicActive && this.bgMusicIndex > 0) {
        this._reportCurrentMusicProgress();
        this.bgMusicIndex -= 1;
        this._startAudioItem(this.bgMusicQueue[this.bgMusicIndex]);
      }
    });
    this.miniNextBtn.addEventListener('click', () => {
      if (this.bgMusicActive && this.bgMusicIndex < this.bgMusicQueue.length - 1) {
        this._reportCurrentMusicProgress();
        this.bgMusicIndex += 1;
        this._startAudioItem(this.bgMusicQueue[this.bgMusicIndex]);
      }
    });
    this.miniPlayBtn.addEventListener('click', () => {
      if (this.audioEl.paused) this.audioEl.play().catch(() => {});
      else this.audioEl.pause();
    });
    this.miniStopBtn.addEventListener('click', () => this.stopBackgroundMusic());

    // Reader controls
    document.getElementById('btn-reader-font-dec').addEventListener('click', () => {
      this.readerFontPx = Math.max(16, this.readerFontPx - 3);
      this.readerBody.style.fontSize = `${this.readerFontPx}px`;
    });
    document.getElementById('btn-reader-font-inc').addEventListener('click', () => {
      this.readerFontPx = Math.min(38, this.readerFontPx + 3);
      this.readerBody.style.fontSize = `${this.readerFontPx}px`;
    });
    document.getElementById('btn-reader-rate').addEventListener('click', () => this.openReaderRatingModal());
    document.getElementById('btn-reader-close').addEventListener('click', () => this.close());
    document.getElementById('btn-reader-rating-close').addEventListener('click', () => this.closeReaderRatingModal());

    // Reveal HUD on mouse move inside player
    this.overlay.addEventListener('mousemove', () => {
      if (this.isOpen && this.mode !== 'reader') this.showHud();
    });
  }

  _activeMediaEl() {
    if (this.mode === 'audio') return this.audioEl;
    if (this.mode === 'video' || this.mode === 'youtube') return this.videoEl;
    return null;
  }

  async open(queue, startIndex = 0, { resumeExistingAudio = false } = {}) {
    if (!Array.isArray(queue) || queue.length === 0) return;
    this.lastReturnFocusEl = this.nav.focusedEl;
    this.queue = queue;
    this.index = Math.max(0, Math.min(queue.length - 1, startIndex));
    this.isOpen = true;

    this.overlay.classList.remove('is-hidden');
    // Hide the underlying browse shell completely so the left nav menu & grid
    // can never appear over or bleed through fullscreen video on Samsung TV.
    if (this.appShell) this.appShell.classList.add('is-hidden');
    this.miniBar.classList.add('is-hidden');
    this.nav.pushScope(this.overlay);

    await this._loadCurrent({ resumeExistingAudio });
  }

  async _loadCurrent({ resumeExistingAudio = false } = {}) {
    const item = this.queue[this.index];
    if (!item) return;
    this.currentItem = item;
    const token = ++this._playToken;

    this._stopSlideshow();
    this._stopVideoOnly();
    this._hideAllStages();
    this.closeReaderRatingModal();

    const mt = item.media_type;
    if (mt === 'youtube') {
      this.mode = 'youtube';
    } else if (mt === 'video') {
      this.mode = 'video';
    } else if (mt === 'audio') {
      this.mode = 'audio';
    } else if (mt === 'image') {
      this.mode = 'image';
    } else if (mt === 'text' || mt === 'web') {
      this.mode = 'reader';
    } else {
      // Other binary/document types: show info toast or open natively in browser
      if (window.location.protocol.startsWith('http') && item.stream_url) {
        window.open(this.api.mediaUrl(item.stream_url), '_blank');
      } else {
        this.onToast(`Cannot preview ${item.base_name} directly on TV`);
      }
      this.close();
      return;
    }

    // Pause background music if switching to video/YouTube
    if ((this.mode === 'video' || this.mode === 'youtube') && !this.audioEl.paused) {
      this.stopBackgroundMusic();
    }

    if (this.mode === 'reader') {
      await this._loadReader(item, token);
      return;
    }

    this.hud.classList.remove('is-hidden');
    this._configureHudForMode(item);
    this._renderRatingButtons(this.hudRatingButtons, item);
    this._renderUpNext();
    this.showHud(this.mode === 'video' || this.mode === 'youtube');

    if (this.mode === 'image') {
      this._loadPhoto(item);
    } else if (this.mode === 'audio') {
      this.musicStage.classList.remove('is-hidden');
      this.musicNowTitle.textContent = item.title || item.base_name;
      this.musicNowSubtitle.textContent = item.subtitle || '';
      if (!resumeExistingAudio) {
        this._startAudioItem(item);
      } else {
        this._syncProgress();
        this._updatePlayButton(this.audioEl.paused);
      }
      this.nav.focus(this.btnPlay, { scroll: false });
    } else if (this.mode === 'youtube') {
      await this._loadYoutubeVideo(item, token);
    } else if (this.mode === 'video') {
      await this._loadLocalVideo(item, token);
    }
  }

  _hideAllStages() {
    this.videoEl.classList.add('is-hidden');
    this.avplaySurface.classList.add('is-hidden');
    this.photoStage.classList.add('is-hidden');
    this.musicStage.classList.add('is-hidden');
    this.readerStage.classList.add('is-hidden');
    this.hud.classList.add('is-hidden');
    this._setSpinner(false);
  }

  _setSpinner(visible, text = 'Loading...') {
    this.spinnerText.textContent = text;
    this.spinner.classList.toggle('is-hidden', !visible);
  }

  _configureHudForMode(item) {
    this.hudTitle.textContent = item.title || item.base_name;
    this.hudSubtitle.textContent = item.subtitle || '';

    const badges = [];
    if (item.user_rating != null) badges.push(`★ ${Number(item.user_rating).toFixed(1)}`);
    else if (item.model_rating != null) badges.push(`Pred ${Number(item.model_rating).toFixed(1)}`);
    if (this.queue.length > 1) badges.push(`${this.index + 1} / ${this.queue.length}`);
    this.hudBadges.innerHTML = badges
      .map((b) => `<span class="hud-badge">${this._escape(b)}</span>`)
      .join('');

    const isTimeBased = this.mode === 'video' || this.mode === 'youtube' || this.mode === 'audio';
    this.hudProgressWrap.classList.toggle('is-hidden', !isTimeBased);
    this.btnRew.classList.toggle('is-hidden', !isTimeBased);
    this.btnFwd.classList.toggle('is-hidden', !isTimeBased);
    this.btnPlay.classList.toggle('is-hidden', !isTimeBased);
    this.btnSlideshow.classList.toggle('is-hidden', this.mode !== 'image');
    this.btnQuality.classList.toggle('is-hidden', this.mode !== 'youtube');
    this.btnQuality.textContent = `${this.youtubeQuality}p`;
    if (this.btnNormalize) {
      this.btnNormalize.classList.toggle('is-hidden', !isTimeBased);
      this._syncNormalizeButton();
    }
    this.btnBackground.classList.toggle('is-hidden', this.mode !== 'audio');

    const canSim =
      (this.mode === 'image' || this.mode === 'audio' || this.mode === 'video') &&
      item.file_path &&
      item.file_path.startsWith('osfs://');
    this.btnSimilar.classList.toggle('is-hidden', !canSim);

    this.btnPrev.disabled = this.index <= 0;
    this.btnNext.disabled = this.index >= this.queue.length - 1;
  }

  _renderRatingButtons(container, item) {
    container.innerHTML = '';
    const current = item.user_rating != null ? Math.round(Number(item.user_rating)) : null;
    for (let score = 0; score <= 10; score++) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'rate-btn' + (current === score ? ' is-selected' : '');
      btn.textContent = String(score);
      btn.setAttribute('data-focusable', '');
      btn.addEventListener('click', () => this._submitRating(item, score, container));
      container.appendChild(btn);
    }
  }

  async _submitRating(item, score, container) {
    try {
      await this.api.rateItem({
        module: item.module,
        file_path: item.file_path,
        rating: score,
        hash: item.hash,
      });
      item.user_rating = score;
      this._renderRatingButtons(container, item);
      if (this.mode !== 'reader') this._configureHudForMode(item);
      this.onToast(`Rated ${score}/10`);
      if (this.onRated) this.onRated(item, score);
    } catch (err) {
      this.onToast(`Rating failed: ${err.message}`);
    }
  }

  _renderUpNext() {
    const upcoming = this.queue.slice(this.index + 1, this.index + 8);
    if (upcoming.length === 0) {
      this.hudUpNextWrap.classList.add('is-hidden');
      this.hudUpNextList.innerHTML = '';
      return;
    }
    this.hudUpNextWrap.classList.remove('is-hidden');
    this.hudUpNextList.innerHTML = '';
    upcoming.forEach((nextItem, offset) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'upnext-chip';
      btn.setAttribute('data-focusable', '');
      btn.textContent = `${offset + 1}. ${nextItem.title || nextItem.base_name}`;
      btn.addEventListener('click', () => {
        this.index = this.index + 1 + offset;
        this._loadCurrent();
      });
      this.hudUpNextList.appendChild(btn);
    });
  }

  // ---- Local Video (Direct Play + HLS fallback + Tizen AVPlay hook) ----

  async _loadLocalVideo(item, token) {
    this.videoEl.classList.remove('is-hidden');
    this._setSpinner(true, 'Starting video...');
    this.api.trackEvent({ module: 'videos', event: 'play', file_path: item.file_path });

    // Try Tizen AVPlay hardware direct play first when packaged on Samsung TV
    const directUrl = this.api.mediaUrl(item.stream_url);
    if (window.ANAG_TIZEN && typeof window.ANAG_TIZEN.playAVPlay === 'function') {
      try {
        const started = await window.ANAG_TIZEN.playAVPlay(directUrl, {
          onTimeUpdate: (cur, dur) => this._renderTime(cur, dur),
          onEnded: () => {
            if (this.index < this.queue.length - 1) this.step(1);
          },
        });
        if (started && token === this._playToken) {
          this.usingAvPlay = true;
          this.avPlayPaused = false;
          document.documentElement.classList.add('is-avplay-active');
          this.videoEl.classList.add('is-hidden');
          this.avplaySurface.classList.remove('is-hidden');
          this._setSpinner(false);
          this.nav.focus(this.btnPlay, { scroll: false });
          this.showHud(true, 2200);
          return;
        }
      } catch (_) {
        // Fall through to HTML5 / HLS playback
      }
    }

    if (item.needs_hls) {
      await this._startHlsPlayback(item, token);
    } else {
      this._startDirectVideoWithHlsFallback(item, directUrl, token);
    }
    this.nav.focus(this.btnPlay, { scroll: false });
  }

  _syncNormalizeButton() {
    if (!this.btnNormalize) return;
    this.btnNormalize.textContent = `Loudness: ${this.normalizer.enabled ? 'On' : 'Off'}`;
  }

  _startDirectVideoWithHlsFallback(item, directUrl, token) {
    // Enable client-side real-time loudness normalization for Direct Play
    this.normalizer.setBypass(false);
    this.normalizer.attach(this.videoEl);
    this.normalizer.resetGain();

    let fellBack = false;
    const triggerFallback = (msg) => {
      if (fellBack || token !== this._playToken) return;
      fellBack = true;
      this.videoEl.removeEventListener('error', onError);
      this.videoEl.removeEventListener('loadeddata', onReady);
      this.videoEl.removeEventListener('playing', onPlayingCheck);
      this.onToast(msg || 'Switching to server HLS stream...');
      this._startHlsPlayback(item, token);
    };
    const onError = () => triggerFallback('Switching to server HLS stream...');
    const checkHasVideoTrack = () => {
      if (fellBack || token !== this._playToken) return;
      // Many smart TVs decode audio (AAC) while silently failing on unsupported
      // video codecs (10-bit H.264, HEVC/hev1, AV1, MPEG-4), leaving videoWidth === 0.
      if (this.videoEl.videoWidth === 0 || this.videoEl.videoHeight === 0) {
        triggerFallback('Unsupported video codec — switching to HLS...');
      }
    };
    const onPlayingCheck = () => {
      setTimeout(checkHasVideoTrack, 700);
    };
    const onReady = () => {
      if (fellBack || token !== this._playToken) return;
      this._setSpinner(false);
      this.videoEl.play().catch(() => {});
      setTimeout(checkHasVideoTrack, 900);
    };

    this.videoEl.addEventListener('error', onError, { once: true });
    this.videoEl.addEventListener('loadeddata', onReady, { once: true });
    this.videoEl.addEventListener('playing', onPlayingCheck, { once: true });
    this.videoEl.src = directUrl;
    this.videoEl.load();
  }

  async _startHlsPlayback(item, token) {
    // Server FFmpeg HLS already applies EBU R128 loudnorm (-16 LUFS); bypass
    // client leveling so audio is never double-compressed.
    this.normalizer.setBypass(true);
    this._setSpinner(true, 'Transcoding video stream (HLS)...');
    try {
      const resp = await this.api.startHls(item.file_path);
      if (token !== this._playToken) {
        if (resp.stream_id) this.api.stopHls(resp.stream_id).catch(() => {});
        return;
      }
      this.activeHlsStreamId = resp.stream_id;
      const playlistUrl = this.api.mediaUrl(resp.stream_url);
      const isTizen = /Tizen/i.test(navigator.userAgent || '') || typeof window.tizen !== 'undefined';
      const supportsNativeHls = Boolean(this.videoEl.canPlayType('application/vnd.apple.mpegurl'));

      const startHlsJs = () => {
        if (!window.Hls || !window.Hls.isSupported()) {
          this._setSpinner(false);
          this.onToast('HLS streaming not supported in this browser.');
          return;
        }
        const hls = new window.Hls({
          maxBufferLength: 60,
          maxMaxBufferLength: 120,
          // Disable Blob Web Workers on Samsung Tizen / file:// origin where
          // MSE worker threads commonly stall video frames (audio-only black screen).
          enableWorker: !(isTizen || window.location.protocol === 'file:'),
          lowLatencyMode: false,
          backBufferLength: 30,
          xhrSetup: (xhr) => {
            if (this.api.token) {
              xhr.setRequestHeader('Authorization', `Bearer ${this.api.token}`);
            }
          },
        });
        this.hlsInstance = hls;
        hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
          if (token !== this._playToken) return;
          this._setSpinner(false);
          this.videoEl.play().catch(() => {});
        });
        hls.on(window.Hls.Events.ERROR, (_ev, data) => {
          if (data && data.fatal) {
            if (data.type === window.Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
            else if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
          }
        });
        hls.loadSource(playlistUrl);
        hls.attachMedia(this.videoEl);
      };

      // On Samsung Tizen TVs, native HTML5 HLS playback avoids Tizen's fragile MSE
      // pipeline (which often yields audio-only black screens with hls.js).
      if (isTizen && supportsNativeHls) {
        let nativeFailed = false;
        const onNativeErr = () => {
          if (nativeFailed || token !== this._playToken) return;
          nativeFailed = true;
          startHlsJs();
        };
        this.videoEl.addEventListener('error', onNativeErr, { once: true });
        this.videoEl.addEventListener('loadedmetadata', () => {
          if (nativeFailed || token !== this._playToken) return;
          this._setSpinner(false);
          this.videoEl.play().catch(() => {});
        }, { once: true });
        this.videoEl.src = playlistUrl;
        this.videoEl.load();
      } else if (window.Hls && window.Hls.isSupported()) {
        startHlsJs();
      } else if (supportsNativeHls) {
        this.videoEl.src = playlistUrl;
        this.videoEl.addEventListener('loadedmetadata', () => {
          if (token !== this._playToken) return;
          this._setSpinner(false);
          this.videoEl.play().catch(() => {});
        }, { once: true });
      } else {
        this._setSpinner(false);
        this.onToast('HLS streaming not supported in this browser.');
      }
    } catch (err) {
      this._setSpinner(false);
      this.onToast(`Stream failed: ${err.message}`);
    }
  }

  // ---- YouTube Module Video ----

  async _loadYoutubeVideo(item, token) {
    this.videoEl.classList.remove('is-hidden');
    this.normalizer.setBypass(false);
    this.normalizer.attach(this.videoEl);
    this.normalizer.resetGain();
    this._setSpinner(true, `Resolving YouTube stream (${this.youtubeQuality}p)...`);
    try {
      const resp = await this.api.resolveYoutubeStream(item.youtube_id, this.youtubeQuality);
      if (token !== this._playToken) return;
      const playUrl = this.api.mediaUrl(resp.stream_url);
      this.api.trackEvent({ module: 'YouTube', event: 'view', youtube_id: item.youtube_id });

      const checkYtVideo = () => {
        if (token !== this._playToken) return;
        if (this.videoEl.videoWidth === 0 || this.videoEl.videoHeight === 0) {
          const nextQ = this.youtubeQuality === '1080' ? '720' : (this.youtubeQuality === '720' ? '480' : null);
          if (nextQ) {
            this.youtubeQuality = nextQ;
            this.btnQuality.textContent = `${nextQ}p`;
            this.onToast(`Switching YouTube stream to ${nextQ}p...`);
            this._loadYoutubeVideo(item, token);
          }
        }
      };

      this.videoEl.addEventListener('loadeddata', () => {
        if (token !== this._playToken) return;
        this._setSpinner(false);
        this.videoEl.play().catch(() => {});
        setTimeout(checkYtVideo, 1000);
      }, { once: true });
      this.videoEl.addEventListener('error', () => {
        if (token !== this._playToken) return;
        this._setSpinner(false);
        this.onToast('YouTube stream error — try toggling quality or updating cookies.txt.');
      }, { once: true });
      this.videoEl.src = playUrl;
      this.videoEl.load();
      this.nav.focus(this.btnPlay, { scroll: false });
    } catch (err) {
      this._setSpinner(false);
      this.onToast(err.message || 'Could not resolve YouTube stream');
    }
  }

  cycleYoutubeQuality() {
    if (this.mode !== 'youtube' || !this.currentItem) return;
    const idx = YOUTUBE_QUALITIES.indexOf(this.youtubeQuality);
    this.youtubeQuality = YOUTUBE_QUALITIES[(idx + 1) % YOUTUBE_QUALITIES.length];
    this.btnQuality.textContent = `${this.youtubeQuality}p`;
    this.onToast(`YouTube quality: ${this.youtubeQuality}p`);
    this._loadCurrent();
  }

  // ---- Music Playback & Background Persistence ----

  _startAudioItem(item) {
    if (!item || !item.stream_url) return;
    this.normalizer.setBypass(false);
    this.normalizer.attach(this.audioEl);
    this.normalizer.resetGain();
    this.bgMusicActive = true;
    this.bgMusicQueue = this.queue.length ? this.queue : this.bgMusicQueue;
    this.bgMusicIndex = this.isOpen && this.mode === 'audio' ? this.index : this.bgMusicIndex;
    this.miniTitle.textContent = item.title || item.base_name;
    this.audioEl.src = this.api.mediaUrl(item.stream_url);
    this.audioEl.play().catch(() => {});
    this.api.trackEvent({ module: 'music', event: 'play', file_path: item.file_path });
  }

  _reportCurrentMusicProgress() {
    if (!this.audioEl || !Number.isFinite(this.audioEl.duration) || this.audioEl.duration <= 0) return;
    const ratio = Math.max(0, Math.min(1, this.audioEl.currentTime / this.audioEl.duration));
    this._reportMusicPlayRate(ratio);
  }

  _reportMusicPlayRate(ratio) {
    const item = (this.isOpen && this.mode === 'audio')
      ? this.currentItem
      : this.bgMusicQueue[this.bgMusicIndex];
    if (!item || item.module !== 'music' || !item.file_path) return;
    this.api.trackEvent({
      module: 'music',
      event: 'play_rate',
      file_path: item.file_path,
      play_rate: Number(ratio.toFixed(3)),
    });
  }

  minimizeMusicToBackground() {
    if (this.mode !== 'audio') return;
    this.bgMusicActive = true;
    this.bgMusicQueue = this.queue;
    this.bgMusicIndex = this.index;
    this.miniTitle.textContent = (this.currentItem && (this.currentItem.title || this.currentItem.base_name)) || 'Music';
    this.close({ keepAudio: true });
    this.miniBar.classList.remove('is-hidden');
  }

  stopBackgroundMusic() {
    this._reportCurrentMusicProgress();
    this.audioEl.pause();
    this.audioEl.src = '';
    this.bgMusicActive = false;
    this.bgMusicQueue = [];
    this.miniBar.classList.add('is-hidden');
  }

  // ---- Photo Viewer & Slideshow ----

  _loadPhoto(item) {
    this.photoStage.classList.remove('is-hidden');
    this._setSpinner(true, 'Loading photo...');
    // Use 1280px resized copy on TV to protect TV RAM while staying sharp on 1080p/4K UI
    const photoUrl = item.thumb_url
      ? this.api.mediaUrl(item.thumb_url.replace(/w=\d+/, 'w=1280'))
      : this.api.mediaUrl(item.stream_url);
    this.photoImg.onload = () => this._setSpinner(false);
    this.photoImg.onerror = () => {
      this._setSpinner(false);
      this.onToast('Failed to load image');
    };
    this.photoImg.src = photoUrl;
    this.nav.focus(this.btnNext.disabled ? this.btnClose : this.btnNext, { scroll: false });
  }

  toggleSlideshow() {
    if (this.slideshowTimer) {
      this._stopSlideshow();
      this.onToast('Slideshow paused');
    } else {
      this.btnSlideshow.textContent = 'Stop Slideshow';
      this.onToast('Slideshow started (5s)');
      this.slideshowTimer = setInterval(() => {
        if (this.index < this.queue.length - 1) {
          this.step(1);
        } else {
          this.index = 0;
          this._loadCurrent();
        }
      }, 5000);
    }
  }

  _stopSlideshow() {
    if (this.slideshowTimer) {
      clearInterval(this.slideshowTimer);
      this.slideshowTimer = null;
    }
    this.btnSlideshow.textContent = 'Slideshow';
  }

  // ---- Text & WebSearch 10-Foot Reader ----

  async _loadReader(item, token) {
    this.readerStage.classList.remove('is-hidden');
    this.readerTitle.textContent = item.title || item.base_name;
    this.readerSubtitle.textContent = item.subtitle || item.url || '';
    this.readerBody.style.fontSize = `${this.readerFontPx}px`;
    this.readerBody.innerHTML = '';
    this._setSpinner(true, 'Loading text...');

    try {
      const data = await this.api.getTextContent(item.module, item.file_path);
      if (token !== this._playToken) return;
      this._setSpinner(false);
      if (data.is_markdown && window.marked && window.DOMPurify) {
        this.readerBody.innerHTML = window.DOMPurify.sanitize(window.marked.parse(data.content || ''));
      } else {
        const pre = document.createElement('pre');
        pre.style.whiteSpace = 'pre-wrap';
        pre.textContent = data.content || '';
        this.readerBody.appendChild(pre);
      }
      this.readerBody.scrollTop = 0;
      if (item.module === 'WebSearch' && item.hash) {
        this.api.trackEvent({ module: 'WebSearch', event: 'view', hash: item.hash });
      }
      this.nav.focus(document.getElementById('btn-reader-close'), { scroll: false });
    } catch (err) {
      this._setSpinner(false);
      this.readerBody.textContent = `Could not load content: ${err.message}`;
    }
  }

  openReaderRatingModal() {
    if (!this.currentItem) return;
    this._renderRatingButtons(this.readerRatingButtons, this.currentItem);
    this.readerRatingModal.classList.remove('is-hidden');
    this.nav.pushScope(this.readerRatingModal);
    this.nav.focusFirst(this.readerRatingModal);
  }

  closeReaderRatingModal() {
    if (this.readerRatingModal.classList.contains('is-hidden')) return;
    this.readerRatingModal.classList.add('is-hidden');
    this.nav.popScope(this.readerRatingModal);
    this.nav.focus(document.getElementById('btn-reader-rate'), { scroll: false });
  }

  // ---- Transport, HUD & Cleanup ----

  togglePlayPause() {
    if (this.usingAvPlay && window.ANAG_TIZEN) {
      const paused = window.ANAG_TIZEN.toggleAVPlay();
      this.avPlayPaused = Boolean(paused);
      this._updatePlayButton(paused);
      this.showHud(!paused);
      return;
    }
    const media = this._activeMediaEl();
    if (!media) return;
    if (media.paused) media.play().catch(() => {});
    else media.pause();
    this.showHud();
  }

  seekRelative(deltaSec) {
    if (this.usingAvPlay && window.ANAG_TIZEN) {
      window.ANAG_TIZEN.seekAVPlay(deltaSec);
      this.showHud();
      return;
    }
    const media = this._activeMediaEl();
    if (!media || !Number.isFinite(media.duration)) return;
    media.currentTime = Math.max(0, Math.min(media.duration, media.currentTime + deltaSec));
    this._syncProgress();
    this.showHud();
  }

  step(delta) {
    const nextIdx = this.index + delta;
    if (nextIdx < 0 || nextIdx >= this.queue.length) return;
    if (this.mode === 'audio') this._reportCurrentMusicProgress();
    this.index = nextIdx;
    this._loadCurrent();
  }

  focusRatingStrip() {
    if (!this.isOpen) return;
    if (this.mode === 'reader') {
      this.openReaderRatingModal();
      return;
    }
    this.showHud(false);
    const first = this.hudRatingButtons.querySelector('[data-focusable]');
    if (first) this.nav.focus(first, { scroll: false });
  }

  _isHudHidden() {
    return this.hud.classList.contains('is-faded') || this.hud.classList.contains('is-hidden');
  }

  _isVideoPlaying() {
    if (this.mode !== 'video' && this.mode !== 'youtube') return false;
    if (this.usingAvPlay) return !this.avPlayPaused;
    const media = this._activeMediaEl();
    return Boolean(media && !media.paused && !media.ended);
  }

  showHud(autoHide = true, delayMs = 3000) {
    clearTimeout(this.hudTimer);
    clearTimeout(this.hudHideCleanupTimer);
    this.hud.classList.remove('is-hidden');
    this.hud.classList.remove('is-faded');
    if (autoHide && (this.mode === 'video' || this.mode === 'youtube')) {
      this.hudTimer = setTimeout(() => {
        if (this.isOpen && this._isVideoPlaying()) {
          this.hideHud();
        }
      }, delayMs);
    }
  }

  hideHud() {
    clearTimeout(this.hudTimer);
    clearTimeout(this.hudHideCleanupTimer);
    this.hud.classList.add('is-faded');
    // Remove focus from HUD buttons so no bright white outline floats over the video
    if (this.nav.focusedEl && this.hud.contains(this.nav.focusedEl)) {
      this.nav.focusedEl.classList.remove('is-focused');
      try { this.nav.focusedEl.blur(); } catch (_) {}
    }
    // Remove HUD from layout/compositor once the fade finishes so Tizen WebView
    // cannot leave any residual foreground overlay above hardware video frames.
    this.hudHideCleanupTimer = setTimeout(() => {
      if (this.hud.classList.contains('is-faded')) {
        this.hud.classList.add('is-hidden');
      }
    }, 220);
  }

  /** Called by app.js on Back key: hide visible HUD on first press while playing,
   *  then close the player on the next Back press (just like YouTube TV). */
  handleBackPress() {
    if (!this.readerRatingModal.classList.contains('is-hidden')) {
      this.closeReaderRatingModal();
      return;
    }
    if (this._isVideoPlaying() && !this._isHudHidden() && this.nav.focusedEl !== this.btnClose) {
      this.hideHud();
      return;
    }
    this.close();
  }

  _updatePlayButton(isPaused) {
    this.btnPlay.textContent = isPaused ? 'Play' : 'Pause';
  }

  _syncProgress() {
    const media = this._activeMediaEl();
    if (!media) return;
    this._renderTime(media.currentTime || 0, media.duration || 0);
  }

  _renderTime(cur, dur) {
    this.hudTimeCur.textContent = formatTime(cur);
    this.hudTimeTot.textContent = formatTime(dur);
    const pct = dur > 0 ? Math.min(100, Math.max(0, (cur / dur) * 100)) : 0;
    this.hudProgressFill.style.width = `${pct}%`;
  }

  handleKeyDown(e, code) {
    if (!this.isOpen) return false;

    // Never intercept Back, Media transport, or Color keys here — let
    // SpatialNavigator route them directly to handleBackPress / handleMediaKey / handleColorKey.
    if (
      code === REMOTE_KEYS.TIZEN_BACK ||
      code === REMOTE_KEYS.WEBOS_BACK ||
      e.key === 'Escape' ||
      e.key === 'Backspace' ||
      code === REMOTE_KEYS.MEDIA_PLAY ||
      code === REMOTE_KEYS.MEDIA_PAUSE ||
      code === REMOTE_KEYS.MEDIA_PLAY_PAUSE ||
      code === REMOTE_KEYS.MEDIA_STOP ||
      code === REMOTE_KEYS.MEDIA_REWIND ||
      code === REMOTE_KEYS.MEDIA_FAST_FORWARD ||
      code === REMOTE_KEYS.MEDIA_NEXT ||
      code === REMOTE_KEYS.MEDIA_PREV ||
      code === REMOTE_KEYS.COLOR_RED ||
      code === REMOTE_KEYS.COLOR_GREEN ||
      code === REMOTE_KEYS.COLOR_YELLOW ||
      code === REMOTE_KEYS.COLOR_BLUE
    ) {
      return false;
    }

    if (this.mode === 'reader') {
      if (!this.readerRatingModal.classList.contains('is-hidden')) return false;
      if (e.key === 'ArrowDown' || code === 40) {
        this.readerBody.scrollBy({ top: 140, behavior: 'smooth' });
        e.preventDefault();
        return true;
      }
      if (e.key === 'ArrowUp' || code === 38) {
        if (this.readerBody.scrollTop > 0) {
          this.readerBody.scrollBy({ top: -140, behavior: 'smooth' });
          e.preventDefault();
          return true;
        }
      }
      return false;
    }

    // Wake faded HUD on directional/Enter press during video playback
    if (this._isHudHidden()) {
      this.showHud();
      if (e.key === 'ArrowLeft' || code === 37) {
        e.preventDefault();
        this.seekRelative(-15);
        return true;
      }
      if (e.key === 'ArrowRight' || code === 39) {
        e.preventDefault();
        this.seekRelative(15);
        return true;
      }
      if (e.key === 'Enter' || code === 13 || e.key === ' ') {
        e.preventDefault();
        this.togglePlayPause();
        return true;
      }
      this.nav.focus(this.btnPlay, { scroll: false });
      e.preventDefault();
      return true;
    }

    this.showHud();
    return false;
  }

  handleMediaKey(action) {
    if (!this.isOpen && !this.bgMusicActive) return;
    if (action === 'play-pause') this.togglePlayPause();
    else if (action === 'play') {
      const m = this._activeMediaEl() || (this.bgMusicActive ? this.audioEl : null);
      if (m) m.play().catch(() => {});
    } else if (action === 'pause') {
      const m = this._activeMediaEl() || (this.bgMusicActive ? this.audioEl : null);
      if (m) m.pause();
    } else if (action === 'stop') {
      if (this.isOpen) this.close();
      else this.stopBackgroundMusic();
    } else if (action === 'rewind') this.seekRelative(-15);
    else if (action === 'forward') this.seekRelative(15);
    else if (action === 'next') this.step(1);
    else if (action === 'prev') this.step(-1);
  }

  _stopVideoOnly() {
    document.documentElement.classList.remove('is-avplay-active');
    if (this.usingAvPlay && window.ANAG_TIZEN) {
      window.ANAG_TIZEN.stopAVPlay();
      this.usingAvPlay = false;
    }
    if (this.hlsInstance) {
      try {
        this.hlsInstance.destroy();
      } catch (_) {}
      this.hlsInstance = null;
    }
    if (this.activeHlsStreamId) {
      const sid = this.activeHlsStreamId;
      this.activeHlsStreamId = null;
      this.api.stopHls(sid).catch(() => {});
    }
    this.videoEl.pause();
    this.videoEl.removeAttribute('src');
    this.videoEl.load();
  }

  close({ keepAudio = false } = {}) {
    if (!this.isOpen) return;
    if (!this.readerRatingModal.classList.contains('is-hidden')) {
      this.closeReaderRatingModal();
      return;
    }
    this._playToken++;
    clearTimeout(this.hudTimer);
    clearTimeout(this.hudHideCleanupTimer);
    this._stopSlideshow();
    this._stopVideoOnly();

    if (this.mode === 'audio' && !keepAudio) {
      this._reportCurrentMusicProgress();
      if (!this.audioEl.paused) {
        // Keep playing in mini-bar only when user explicitly requested background
        this.audioEl.pause();
        this.bgMusicActive = false;
      }
    }

    this.isOpen = false;
    this.mode = null;
    this.overlay.classList.add('is-hidden');
    if (this.appShell) this.appShell.classList.remove('is-hidden');
    this.nav.popScope(this.overlay);

    if (this.bgMusicActive) {
      this.miniBar.classList.remove('is-hidden');
    }

    if (this.lastReturnFocusEl) {
      this.nav.focus(this.lastReturnFocusEl, { scroll: false });
    } else {
      this.nav.focusFirst();
    }
  }

  _escape(str) {
    return String(str || '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[c]));
  }
}
