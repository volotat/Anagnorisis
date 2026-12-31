/**
 * clients/webapp/js/viewers.js — Declarative item viewers/players for the desktop webapp.
 *
 * Each viewer implements a small uniform lifecycle driven by `schema.viewer.kind`:
 *   - `external_open`: open in new browser tab / download
 *   - `image_lightbox`: PhotoSwipe gallery with interactive StarRating caption
 *   - `audio_deck`: persistent bottom SongControlPanel + slide-out PlaylistManager drawer
 *   - `video_hls`: HLS.js / native HLS modal player with prev/next + StarRating
 *   - `text_editor`: Raw / Markdown / HTML live-preview modal editor with StarRating
 *   - `youtube_player`: stream modal with quality picker + cookies.txt recovery + StarRating
 *   - `markdown_reader`: sanitized Markdown modal with external link + StarRating
 */
import StarRatingComponent from './components/StarRating.js';
import PlaylistManager from './components/PlaylistManager.js';
import SongControlPanel from './components/SongControlPanel.js';
import { AudioNormalizer } from './components/AudioNormalizer.js';

const sharedAudioNormalizer = new AudioNormalizer();

/** Safely encode VFS paths containing '#', '?', or '%' into `/files/<path>`. */
export function buildServeUrl(vfsPath, download = false) {
  if (!vfsPath) return '#';
  const schemeIdx = vfsPath.indexOf('://');
  let encoded;
  if (schemeIdx !== -1) {
    const scheme = vfsPath.slice(0, schemeIdx + 3);
    const rest = vfsPath.slice(schemeIdx + 3);
    encoded = scheme + rest.split('/').map((seg) => encodeURIComponent(seg)).join('/');
  } else {
    encoded = vfsPath.split('/').map((seg) => encodeURIComponent(seg)).join('/');
  }
  return '/files/' + encoded + (download ? '?download=1' : '');
}

export function openFileInNewTab(fileData) {
  window.open(buildServeUrl(fileData.file_path, false), '_blank', 'noopener,noreferrer');
}

export function downloadFile(fileData) {
  const a = document.createElement('a');
  a.href = buildServeUrl(fileData.file_path, true);
  a.download = fileData.base_name || '';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function renderMarkdownSafe(textContent) {
  try {
    if (window.marked) {
      window.marked.setOptions({ breaks: true, gfm: true });
      const html = window.marked.parse(textContent || '');
      return window.DOMPurify ? window.DOMPurify.sanitize(html) : html;
    }
  } catch (err) {
    console.error('Error parsing markdown:', err);
  }
  const pre = document.createElement('pre');
  pre.textContent = textContent || '';
  return pre.outerHTML;
}

/**
 * Instantiate the appropriate declarative viewer controller for `schema`.
 */
export function createViewer({ schema, socket, rootEl, openActionById }) {
  const kind = (schema.viewer && schema.viewer.kind) || 'external_open';
  const events = schema.events || {};
  const canWrite = !!(window.ANAGNORISIS_USER && window.ANAGNORISIS_USER.canWriteFiles);

  if (kind === 'external_open') {
    return {
      kind,
      open: (fileData) => openFileInNewTab(fileData),
      onFilesLoaded() {},
      onGridRendered() {},
    };
  }

  if (kind === 'image_lightbox') {
    let lightbox = null;
    return {
      kind,
      open() {},
      onFilesLoaded() {},
      async onGridRendered() {
        try {
          if (lightbox) {
            lightbox.destroy();
            lightbox = null;
          }
          const mod = await import('/static/photoswipe/photoswipe-lightbox.esm.js');
          const PhotoSwipeLightbox = mod.default;
          lightbox = new PhotoSwipeLightbox({
            gallery: '#file_grid_inner_container',
            children: '.pswp-gallery__item',
            pswpModule: () => import('/static/photoswipe/photoswipe.esm.js'),
          });
          lightbox.on('uiRegister', () => {
            lightbox.pswp.ui.registerElement({
              name: 'custom-caption',
              order: 9,
              isButton: false,
              appendTo: 'root',
              html: '',
              onInit: (el) => {
                let hiddenCaption = null;
                let originalParent = null;
                lightbox.pswp.on('change', () => {
                  const currEl = lightbox.pswp.currSlide?.data?.element;
                  if (originalParent && hiddenCaption) {
                    originalParent.append(hiddenCaption);
                    hiddenCaption.style.display = 'none';
                  }
                  if (currEl) {
                    hiddenCaption = currEl.querySelector('.hidden-caption-content');
                    if (hiddenCaption) {
                      originalParent = hiddenCaption.parentElement;
                      el.innerHTML = '';
                      hiddenCaption.style.display = 'block';
                      el.append(hiddenCaption);
                    }
                  }
                });
                lightbox.pswp.on('destroy', () => {
                  if (originalParent && hiddenCaption) {
                    originalParent.append(hiddenCaption);
                    hiddenCaption.style.display = 'none';
                  }
                });
              },
            });
          });
          lightbox.init();
        } catch (err) {
          console.error('Failed to initialize PhotoSwipe lightbox:', err);
        }
      },
    };
  }

  if (kind === 'audio_deck') {
    return _createAudioDeckViewer({ rootEl, socket });
  }

  if (kind === 'video_hls') {
    return _createVideoHlsViewer({ rootEl, socket, events });
  }

  if (kind === 'text_editor') {
    return _createTextEditorViewer({ rootEl, socket, events, canWrite });
  }

  if (kind === 'youtube_player') {
    return _createYouTubeViewer({ rootEl, socket, events, schema, openActionById });
  }

  if (kind === 'markdown_reader') {
    return _createMarkdownReaderViewer({ rootEl, socket, events });
  }

  return {
    kind,
    open: (fileData) => openFileInNewTab(fileData),
    onFilesLoaded() {},
    onGridRendered() {},
  };
}

// ── Audio Deck Viewer (Music) ────────────────────────────────────────────────

function _createAudioDeckViewer({ rootEl, socket }) {
  const deckWrap = document.createElement('div');
  deckWrap.innerHTML = `
    <audio controls id="audio_player" crossorigin="anonymous" autoplay class="is-hidden"></audio>
    <nav id="song_control_panel_dectivated" class="navbar is-fixed-bottom is-mobile is-light m-0 p-4 is-flex is-flex-direction-column song-control-panel">
      <div class="navbar-item level is-justify-content-center">
        <button class="button is-info update_playlist" disabled>Play as playlist</button>
      </div>
    </nav>
    <nav id="song_control_panel_activated" class="navbar level is-mobile is-fixed-bottom m-0 p-4 is-light is-hidden song-control-panel">
      <div class="level-left has-text-centered">
        <div class="tags has-addons are-large">
          <span class="mr-4">
            <figure class="image is-128x128">
              <img src="/static/images/128x128.png" id="song_cover_image" alt="Cover">
            </figure>
          </span>
          <a class="tag button is-size-4" id="prev_btn"><i class="fas fa-backward-fast"></i></a>
          <a class="tag button is-size-4" id="play_btn"><i class="fas fa-solid fa-play"></i></a>
          <a class="tag button is-size-4 mr-4" id="next_btn"><i class="fas fa-forward-fast"></i></a>
        </div>
      </div>
      <div class="level-item has-text-centered">
        <div style="width:100%">
          <div class="level-item">
            <span class="tag is-size-5 mb-6" id="song_label">Band - Title | Album</span>
          </div>
          <progress class="progress" value="0" max="100" id="song_progress"></progress>
        </div>
      </div>
      <div class="level-right has-text-centered is-size-3 is-gapless prevent-select" id="song_rating">
        ◦☆☆☆☆☆☆☆☆☆☆
      </div>
    </nav>
    <aside class="box playlist-panel" id="playlist_panel">
      <div class="panel-block">
        <button class="button has-text-grey-lighter toggle-playlist-btn" id="toggle_playlist_btn">
          <span class="icon is-large"><i class="fas fa-2x fa-solid fa-chevron-left"></i></span>
        </button>
      </div>
      <div class="panel is-info p-4" style="overflow: hidden; height: 100%;">
        <button class="button is-info is-fullwidth mb-4 update_playlist" disabled>Refresh playlist</button>
        <div class="p-4 pb-6" id="playlist_content">
          <p class="is-size-6">Your playlist will be here...</p>
        </div>
      </div>
    </aside>
  `;
  rootEl.appendChild(deckWrap);

  const playlistPanel = deckWrap.querySelector('#playlist_panel');
  const toggleBtn = deckWrap.querySelector('#toggle_playlist_btn');
  toggleBtn.addEventListener('mouseenter', () => { playlistPanel.style.width = '400px'; });
  playlistPanel.addEventListener('mouseleave', () => { playlistPanel.style.width = '0'; });

  const audioPlayer = deckWrap.querySelector('#audio_player');
  audioPlayer.addEventListener('play', () => {
    sharedAudioNormalizer.setBypass(false);
    sharedAudioNormalizer.attach(audioPlayer);
  });
  audioPlayer.addEventListener('loadedmetadata', () => sharedAudioNormalizer.resetGain());
  const playlistManager = new PlaylistManager(
    audioPlayer,
    $('#playlist_content'),
    $('#song_cover_image'),
    $('#song_label'),
    socket
  );
  const songControlPanel = new SongControlPanel(
    audioPlayer,
    $('#song_cover_image'),
    $('#song_label'),
    $('#song_rating'),
    $('#song_progress'),
    socket,
    playlistManager
  );
  playlistManager.songControlPanel = songControlPanel;

  let allFilesPaths = [];
  let lastHighlightedTile = null;

  // Restore saved playback state if available
  try {
    const savedPlaylist = JSON.parse(localStorage.getItem('music_page_playlist'));
    const savedPlayTime = parseFloat(localStorage.getItem('music_page_song_play_time'));
    const savedIndex = parseInt(localStorage.getItem('music_page_current_song_index'), 10);
    const savedIsPlaying = localStorage.getItem('music_page_is_playing');
    if (Array.isArray(savedPlaylist) && savedPlaylist.length > 0 && Number.isFinite(savedIndex)) {
      playlistManager.setPlaylist(savedPlaylist);
      playlistManager.playSongAtIndex(Math.min(savedIndex, savedPlaylist.length - 1));
      audioPlayer.currentTime = savedPlayTime || 0;
      $('#song_control_panel_dectivated').addClass('is-hidden');
      $('#song_control_panel_activated').removeClass('is-hidden');
      if (savedIsPlaying === 'playing') songControlPanel.playSong();
      else songControlPanel.pauseSong();
    }
  } catch (_) {}

  $('.update_playlist').on('click', () => {
    if (!allFilesPaths.length) return;
    playlistManager.setPlaylist(allFilesPaths);
    playlistManager.playSongAtIndex(0);
    songControlPanel.updateButtons();
    $('#song_control_panel_dectivated').addClass('is-hidden');
    $('#song_control_panel_activated').removeClass('is-hidden');
  });

  const highlightTile = (filePath) => {
    const container = rootEl;
    if (!container) return;
    if (lastHighlightedTile) {
      lastHighlightedTile.classList.remove('has-background-info-light', 'is-current-playing');
      lastHighlightedTile.classList.add('has-background-light');
      lastHighlightedTile = null;
    }
    const tiles = container.querySelectorAll('[data-file-path]');
    for (const tile of tiles) {
      if (tile.dataset.filePath === filePath) {
        tile.classList.remove('has-background-light');
        tile.classList.add('has-background-info-light', 'is-current-playing');
        lastHighlightedTile = tile;
        break;
      }
    }
  };
  $(document).on('music:playing', (_e, fp) => highlightTile(fp));

  return {
    kind: 'audio_deck',
    open(fileData) {
      const idx = allFilesPaths.indexOf(fileData.file_path);
      if (allFilesPaths.length > 0 && idx >= 0) {
        playlistManager.setPlaylist(allFilesPaths);
        playlistManager.playSongAtIndex(idx);
      } else {
        playlistManager.setPlaylist([fileData.file_path]);
        playlistManager.playSongAtIndex(0);
      }
      songControlPanel.updateButtons();
      $('#song_control_panel_dectivated').addClass('is-hidden');
      $('#song_control_panel_activated').removeClass('is-hidden');
    },
    onFilesLoaded(response) {
      allFilesPaths = (response && response.all_files_paths) ||
        ((response && response.files_data) || []).map((f) => f.file_path);
      $('.update_playlist').prop('disabled', allFilesPaths.length === 0);
    },
    onGridRendered() {
      if (playlistManager.playlist.length > 0) {
        const curr = playlistManager.playlist[playlistManager.currentSongIndex];
        if (curr) highlightTile(curr.file_path);
      }
    },
  };
}

// ── Video HLS Viewer ─────────────────────────────────────────────────────────

function _createVideoHlsViewer({ rootEl, socket, events }) {
  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.id = 'video-modal';
  modal.innerHTML = `
    <div class="modal-background"></div>
    <div class="modal-content" style="width: min(95vw, calc((100vh - 7rem) * 16 / 9)); max-height: 95vh; margin: 0 auto; display: flex; align-items: center; justify-content: center;">
      <figure class="image is-16by9" style="width: 100%; max-height: 100%;">
        <video id="modal-video-player" class="has-ratio" controls preload="metadata" playsinline>
          Your browser does not support the video tag.
        </video>
        <button class="video-nav is-prev" id="video_prev_btn" title="Previous video" aria-label="Previous video">
          <span><i class="fas fa-chevron-left"></i></span>
        </button>
        <button class="video-nav is-next" id="video_next_btn" title="Next video" aria-label="Next video">
          <span><i class="fas fa-chevron-right"></i></span>
        </button>
      </figure>
    </div>
    <div id="video_modal_rating"></div>
    <button class="modal-close is-large" aria-label="close"></button>
  `;
  rootEl.appendChild(modal);

  const video = modal.querySelector('#modal-video-player');
  const prevBtn = modal.querySelector('#video_prev_btn');
  const nextBtn = modal.querySelector('#video_next_btn');
  const ratingEl = modal.querySelector('#video_modal_rating');

  let playlist = [];
  let currentIndex = 0;
  let playRequest = 0;
  let currentStreamId = null;
  let currentHls = null;

  const stopCurrentStream = () => {
    if (!currentStreamId) return;
    const id = currentStreamId;
    currentStreamId = null;
    if (events.stop_streaming) socket.emit(events.stop_streaming, id);
  };

  const showNowPlaying = (idx, fileData) => {
    prevBtn.toggleAttribute('disabled', idx <= 0);
    nextBtn.toggleAttribute('disabled', idx >= playlist.length - 1);
    if ('mediaSession' in navigator) {
      navigator.mediaSession.metadata = new MediaMetadata({ title: fileData.base_name || '' });
    }
    const info = fileData.file_info || {};
    const star = new StarRatingComponent({
      initialRating: info.user_rating ?? info.model_rating ?? null,
      callback: (rating) => {
        socket.emit(events.rate || 'emit_set_file_rating', {
          file_path: fileData.file_path,
          rating,
        });
        info.user_rating = rating;
        const tileRating = document.querySelector(
          `[data-file-path="${CSS.escape(fileData.file_path)}"] .file-user-rating`
        );
        if (tileRating) {
          tileRating.innerHTML = `<b>User rating:</b>&nbsp;${rating != null ? Number(rating).toFixed(1) : 'N/A'}`;
        }
      },
    });
    star.isUserRated = info.user_rating != null;
    ratingEl.replaceChildren(star.issueNewHtmlComponent({ containerType: 'span', size: 24, isActive: true }));
  };

  const playAt = (idx) => {
    const fileData = playlist[idx];
    if (!fileData) return;
    currentIndex = idx;
    const req = ++playRequest;
    showNowPlaying(idx, fileData);

    if (currentHls) { currentHls.destroy(); currentHls = null; }
    stopCurrentStream();

    socket.emit(events.start_streaming, fileData.file_path, (response) => {
      if (!response || !response.stream_url) return;
      if (req !== playRequest) {
        if (events.stop_streaming) socket.emit(events.stop_streaming, response.stream_id);
        return;
      }
      currentStreamId = response.stream_id;
      if (events.video_start_playing) socket.emit(events.video_start_playing, fileData.file_path);
      video.autoplay = true;

      if (window.Hls && window.Hls.isSupported()) {
        const hls = new window.Hls({
          maxBufferLength: 60,
          maxMaxBufferLength: 120,
          enableWorker: true,
          lowLatencyMode: false,
          backBufferLength: 60,
          nudgeMaxRetry: 10,
          maxFragLookUpTolerance: 1.0,
          maxLoadingDelay: 4,
          manifestLoadingMaxRetry: 6,
          levelLoadingMaxRetry: 6,
          fragLoadingMaxRetry: 6,
          startFragPrefetch: true,
          testBandwidth: false,
        });
        currentHls = hls;
        hls.on(window.Hls.Events.ERROR, (_e, data) => {
          if (data.fatal) {
            if (data.type === window.Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
            else if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
          }
        });
        hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
          video.currentTime = 0;
          setTimeout(() => {
            video.currentTime = 0;
            video.play().catch(() => {});
          }, 100);
        });
        video.currentTime = 0;
        hls.loadSource(response.stream_url);
        hls.attachMedia(video);
      } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
        video.src = response.stream_url;
        video.addEventListener('loadedmetadata', () => video.play(), { once: true });
      } else {
        alert('Your browser does not support HLS streaming.');
      }
    });
  };

  const closeModal = () => {
    modal.classList.remove('is-active');
    playRequest++;
    video.pause();
    video.autoplay = false;
    if (currentHls) { currentHls.destroy(); currentHls = null; }
    video.src = '';
    video.load();
    stopCurrentStream();
  };

  video.addEventListener('ended', () => playAt(currentIndex + 1));
  prevBtn.addEventListener('click', () => playAt(currentIndex - 1));
  nextBtn.addEventListener('click', () => playAt(currentIndex + 1));
  modal.querySelector('.modal-close').addEventListener('click', closeModal);
  modal.querySelector('.modal-background').addEventListener('click', closeModal);

  if ('mediaSession' in navigator) {
    const step = (delta) => {
      if (modal.classList.contains('is-active')) playAt(currentIndex + delta);
    };
    navigator.mediaSession.setActionHandler('previoustrack', () => step(-1));
    navigator.mediaSession.setActionHandler('nexttrack', () => step(1));
  }

  return {
    kind: 'video_hls',
    open(fileData) {
      modal.classList.add('is-active');
      const idx = playlist.findIndex((f) => f.file_path === fileData.file_path);
      playAt(idx >= 0 ? idx : 0);
    },
    onFilesLoaded(response) {
      playlist = (response && response.files_data) || [];
    },
    onGridRendered() {},
  };
}

// ── Text Viewer / Editor Modal ───────────────────────────────────────────────

function _createTextEditorViewer({ rootEl, socket, events, canWrite }) {
  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.id = 'text_file_modal';
  modal.innerHTML = `
    <div class="modal-background text-modal-close"></div>
    <div class="modal-card" style="width: 80%; max-width: 960px; height: 90vh; display: flex; flex-direction: column;">
      <header class="modal-card-head" style="align-items: center;">
        <p class="modal-card-title" id="text_file_modal_title" style="flex: 1 1 0; min-width: 0; overflow: hidden; white-space: nowrap; margin-bottom: 0;">
          <span style="display: inline-block; max-width: 100%; overflow: hidden; white-space: nowrap;">
            <span class="scrolling-title">File Content</span>
          </span>
        </p>
        <span id="text_file_modal_rating" style="flex-shrink: 0; margin-left: 1rem; margin-right: 1rem;"></span>
        <button class="delete text-modal-close" aria-label="close" style="flex-shrink: 0;"></button>
      </header>
      <section class="modal-card-body" style="flex: 1; display: flex; flex-direction: column; padding-bottom: 0;">
        <div class="tabs is-toggle is-fullwidth is-normal" style="flex-shrink: 0; margin-bottom: 1rem;">
          <ul>
            <li class="is-active" data-tab="raw"><a><span>Raw Text</span></a></li>
            <li data-tab="markdown"><a><span>Markdown</span></a></li>
            <li data-tab="html"><a><span>HTML</span></a></li>
          </ul>
        </div>
        <div id="text_viewer_raw" class="tab-content" style="flex: 1; display: flex; flex-direction: column;">
          <textarea class="textarea" id="text_content_textarea" placeholder="File content..." ${canWrite ? '' : 'readonly'}
            style="flex-grow: 1; min-height: 0; font-family: 'Courier New', monospace; resize: none;"></textarea>
        </div>
        <div id="text_viewer_markdown" class="tab-content" style="flex: 1; display: none; flex-direction: column; overflow: auto;">
          <div class="content" id="text_content_markdown" style="height: 100%; border: 1px solid var(--bulma-border-color); padding: 10px; overflow-y: auto;"></div>
        </div>
        <div id="text_viewer_html" class="tab-content" style="flex: 1; display: none; flex-direction: column; overflow: auto;">
          <div class="content" id="text_content_html" style="height: 100%; border: 1px solid var(--bulma-border-color); padding: 10px; overflow-y: auto;"></div>
        </div>
      </section>
      <footer class="modal-card-foot">
        ${canWrite ? '<button class="button is-success mr-2" id="text_save_btn">Save changes</button>' : ''}
        <button class="button text-modal-close">${canWrite ? 'Cancel' : 'Close'}</button>
      </footer>
    </div>
  `;
  rootEl.appendChild(modal);

  let currentFilePath = null;
  const textarea = modal.querySelector('#text_content_textarea');
  const mdEl = modal.querySelector('#text_content_markdown');
  const htmlEl = modal.querySelector('#text_content_html');

  const updateRendered = (text) => {
    mdEl.innerHTML = renderMarkdownSafe(text);
    htmlEl.innerHTML = window.DOMPurify ? window.DOMPurify.sanitize(text || '') : '';
  };

  const showTab = (tabName) => {
    modal.querySelectorAll('.tabs li').forEach((li) => {
      li.classList.toggle('is-active', li.dataset.tab === tabName);
    });
    modal.querySelector('#text_viewer_raw').style.display = tabName === 'raw' ? 'flex' : 'none';
    modal.querySelector('#text_viewer_markdown').style.display = tabName === 'markdown' ? 'flex' : 'none';
    modal.querySelector('#text_viewer_html').style.display = tabName === 'html' ? 'flex' : 'none';
  };

  modal.querySelectorAll('.tabs li').forEach((li) => {
    li.addEventListener('click', () => showTab(li.dataset.tab));
  });
  modal.querySelectorAll('.text-modal-close').forEach((el) => {
    el.addEventListener('click', () => modal.classList.remove('is-active'));
  });
  textarea.addEventListener('input', () => requestAnimationFrame(() => updateRendered(textarea.value)));

  modal.querySelector('#text_save_btn')?.addEventListener('click', () => {
    if (currentFilePath && events.save_content) {
      socket.emit(events.save_content, {
        file_path: currentFilePath,
        text_content: textarea.value,
      });
    }
    modal.classList.remove('is-active');
  });

  if (events.show_content) {
    socket.on(events.show_content, (data) => {
      const text = (data && data.content) || '';
      textarea.value = text;
      updateRendered(text);
    });
  }

  return {
    kind: 'text_editor',
    open(fileData) {
      currentFilePath = fileData.file_path;
      modal.querySelector('#text_file_modal_title .scrolling-title').textContent = fileData.base_name || '';
      const ratingWrap = modal.querySelector('#text_file_modal_rating');
      ratingWrap.innerHTML = '';

      const info = fileData.file_info || {};
      const hasUser = info.user_rating !== null && info.user_rating !== undefined;
      const star = new StarRatingComponent({
        initialRating: hasUser ? info.user_rating : info.model_rating,
        callback: (rating) => {
          socket.emit(events.rate || 'emit_set_file_rating', {
            file_path: fileData.file_path,
            rating,
          });
          info.user_rating = rating;
          star.isUserRated = true;
          star.updateAllContainers();
        },
      });
      star.isUserRated = hasUser;
      ratingWrap.appendChild(star.issueNewHtmlComponent({ containerType: 'span', isActive: true }));

      textarea.value = 'Loading...';
      showTab('raw');
      modal.classList.add('is-active');
      if (events.get_content) {
        socket.emit(events.get_content, { file_path: fileData.file_path });
      }
    },
    onFilesLoaded() {},
    onGridRendered() {},
  };
}

// ── YouTube Stream Player Modal ──────────────────────────────────────────────

function _createYouTubeViewer({ rootEl, socket, events, schema, openActionById }) {
  const viewerSpec = schema.viewer || {};
  const qualities = viewerSpec.qualities || ['2160', '1440', '1080', '720', '480', '360'];
  let currentQuality = viewerSpec.default_quality || '1080';
  let currentFileData = null;

  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.id = 'yt-player-modal';
  modal.innerHTML = `
    <div class="modal-background" id="yt-player-modal-bg"></div>
    <div class="modal-content">
      <video id="yt-modal-video" crossorigin="anonymous" controls playsinline preload="none">
        Your browser does not support the video tag.
      </video>
      <div id="yt-modal-error"></div>
      <div id="yt-modal-info">
        <div style="display:flex; align-items:flex-start; gap:.75rem; flex-wrap:wrap;">
          <div style="flex:1; min-width:0;">
            <div id="yt-modal-title"></div>
            <div id="yt-modal-author"></div>
            <div id="yt-modal-rating-container"></div>
          </div>
          <div style="flex-shrink:0; padding-top:.2rem;">
            <div class="select is-small">
              <select id="yt-quality-select">
                ${qualities.map((q) => `<option value="${q}" ${q === currentQuality ? 'selected' : ''}>${q === '2160' ? '4K (2160p)' : q + 'p'}</option>`).join('')}
              </select>
            </div>
          </div>
        </div>
      </div>
    </div>
    <button class="modal-close is-large" aria-label="close" id="yt-player-modal-close"></button>
  `;
  rootEl.appendChild(modal);

  const video = modal.querySelector('#yt-modal-video');
  video.addEventListener('play', () => {
    sharedAudioNormalizer.setBypass(false);
    sharedAudioNormalizer.attach(video);
  });
  video.addEventListener('loadedmetadata', () => sharedAudioNormalizer.resetGain());
  const errorEl = modal.querySelector('#yt-modal-error');
  const titleEl = modal.querySelector('#yt-modal-title');
  const authorEl = modal.querySelector('#yt-modal-author');
  const ratingEl = modal.querySelector('#yt-modal-rating-container');
  const qualitySel = modal.querySelector('#yt-quality-select');

  const loadStream = (ytId, quality) => {
    errorEl.style.display = 'none';
    errorEl.innerHTML = '';
    const savedTime = video.currentTime || 0;
    socket.emit(events.get_stream_url, {
      youtube_id: ytId,
      quality,
      hash: currentFileData ? currentFileData.hash : '',
    }, (resp) => {
      if (resp && resp.url) {
        video.src = resp.url;
        video.load();
        if (savedTime > 1) {
          video.addEventListener('loadedmetadata', function onMeta() {
            video.removeEventListener('loadedmetadata', onMeta);
            video.currentTime = savedTime;
          });
        }
        video.play().catch(() => {});
      } else {
        errorEl.textContent = 'Could not start stream: ' + ((resp && resp.error) || 'unknown error');
        errorEl.style.display = 'block';
      }
    });
  };

  const closePlayer = () => {
    modal.classList.remove('is-active');
    video.pause();
    video.src = '';
    video.load();
    errorEl.style.display = 'none';
    errorEl.innerHTML = '';
    currentFileData = null;
  };

  video.addEventListener('canplay', () => {
    errorEl.style.display = 'none';
    errorEl.innerHTML = '';
  });

  video.addEventListener('error', async () => {
    if (!currentFileData || !video.src || video.src === window.location.href) return;
    const ytId = (currentFileData.file_info || {}).youtube_id || '';
    if (!ytId) return;
    errorEl.style.display = 'block';
    errorEl.textContent = 'Checking stream…';
    try {
      const endpoint = (viewerSpec.stream_info_endpoint || '/youtube_stream/{youtube_id}?quality={quality}&info=1')
        .replace('{youtube_id}', encodeURIComponent(ytId))
        .replace('{quality}', encodeURIComponent(currentQuality));
      const r = await fetch(endpoint);
      const data = await r.json();
      if (r.status === 403 && data.needs_cookies) {
        errorEl.innerHTML =
          '<strong>YouTube requires sign-in for this video.</strong><br><br>' +
          '<button class="button is-link is-small" id="yt-error-signin-btn">Upload cookies.txt</button>';
        errorEl.querySelector('#yt-error-signin-btn')?.addEventListener('click', () => {
          if (openActionById && viewerSpec.cookies_action_id) {
            openActionById(viewerSpec.cookies_action_id);
          }
        });
      } else {
        errorEl.textContent = 'Could not load video stream: ' + (data.error || 'unknown error');
      }
    } catch (_) {
      errorEl.textContent = 'Could not load video stream.';
    }
  });

  modal.querySelector('#yt-player-modal-bg').addEventListener('click', closePlayer);
  modal.querySelector('#yt-player-modal-close').addEventListener('click', closePlayer);
  qualitySel.addEventListener('change', (e) => {
    currentQuality = e.target.value;
    const ytId = currentFileData && currentFileData.file_info && currentFileData.file_info.youtube_id;
    if (ytId) loadStream(ytId, currentQuality);
  });

  return {
    kind: 'youtube_player',
    open(fileData) {
      const info = fileData.file_info || {};
      const ytId = info.youtube_id || '';
      if (!ytId) { alert('No YouTube ID found for this video.'); return; }
      currentFileData = fileData;
      titleEl.textContent = info.title || fileData.base_name || '';
      authorEl.textContent = info.author || '';
      ratingEl.innerHTML = '';

      const star = new StarRatingComponent({
        initialRating: info.user_rating,
        callback: (val) => {
          socket.emit(events.rate || 'emit_set_file_rating', {
            hash: fileData.hash,
            file_path: fileData.file_path,
            rating: val,
          });
          info.user_rating = val;
        },
      });
      ratingEl.appendChild(star.issueNewHtmlComponent({ containerType: 'span', isActive: true }));

      modal.classList.add('is-active');
      video.src = '';
      video.poster = info.preview_path ? (viewerSpec.thumb_prefix || '/youtube_files/') + info.preview_path : '';
      qualitySel.value = currentQuality;
      loadStream(ytId, currentQuality);
      if (events.mark_viewed) {
        socket.emit(events.mark_viewed, { youtube_id: ytId });
      }
    },
    onFilesLoaded() {},
    onGridRendered() {},
  };
}

// ── Markdown Reader Modal (WebSearch) ────────────────────────────────────────

function _createMarkdownReaderViewer({ rootEl, socket, events }) {
  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.id = 'ws_page_modal';
  modal.innerHTML = `
    <div class="modal-background ws-modal-close"></div>
    <div class="modal-card" style="width: 80%; max-width: 960px; height: 90vh; display: flex; flex-direction: column;">
      <header class="modal-card-head" style="align-items: center;">
        <p class="modal-card-title" id="ws_modal_title" style="flex: 1; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; margin-bottom: 0;">Page Content</p>
        <a id="ws_modal_link" href="#" target="_blank" rel="noopener noreferrer"
           class="button is-small is-link is-outlined ml-3" style="flex-shrink:0;">Open page ↗</a>
        <span id="ws_modal_rating" style="flex-shrink:0; margin-left:1rem; margin-right:1rem;"></span>
        <button class="delete ws-modal-close" aria-label="close" style="flex-shrink:0;"></button>
      </header>
      <section class="modal-card-body" style="flex:1; overflow:auto;">
        <div class="content" id="ws_modal_body">Loading…</div>
      </section>
    </div>
  `;
  rootEl.appendChild(modal);

  modal.querySelectorAll('.ws-modal-close').forEach((el) => {
    el.addEventListener('click', () => modal.classList.remove('is-active'));
  });

  return {
    kind: 'markdown_reader',
    open(fileData) {
      const info = fileData.file_info || {};
      modal.querySelector('#ws_modal_title').textContent = info.title || fileData.base_name || fileData.file_path;
      const linkEl = modal.querySelector('#ws_modal_link');
      const safeHref = (typeof info.url === 'string' && /^https?:\/\//i.test(info.url.trim())) ? info.url.trim() : null;
      if (safeHref) {
        linkEl.href = safeHref;
        linkEl.style.display = '';
      } else {
        linkEl.style.display = 'none';
      }

      const bodyEl = modal.querySelector('#ws_modal_body');
      bodyEl.textContent = 'Loading…';

      const ratingWrap = modal.querySelector('#ws_modal_rating');
      ratingWrap.innerHTML = '';
      const hasUser = info.user_rating !== null && info.user_rating !== undefined;
      const star = new StarRatingComponent({
        initialRating: hasUser ? info.user_rating : info.model_rating,
        callback: (rating) => {
          socket.emit(events.rate || 'emit_set_file_rating', {
            hash: fileData.hash,
            file_path: fileData.file_path,
            rating,
          }, (resp) => {
            if (!resp || !resp.error) {
              info.user_rating = rating;
              star.isUserRated = true;
              star.updateAllContainers();
            }
          });
        },
      });
      star.isUserRated = hasUser;
      ratingWrap.appendChild(star.issueNewHtmlComponent({ containerType: 'span', size: 26, isActive: true }));

      modal.classList.add('is-active');
      if (events.get_content) {
        socket.emit(events.get_content, { file_path: fileData.file_path }, (resp) => {
          if (resp && resp.content) {
            bodyEl.innerHTML = renderMarkdownSafe(resp.content);
          } else {
            bodyEl.textContent = 'Could not load content.';
          }
        });
      }
    },
    onFilesLoaded() {},
    onGridRendered() {},
  };
}
