import FolderViewComponent from '/modules/FolderViewComponent.js';
import FileGridComponent from '/modules/FileGridComponent.js';
import PaginationComponent from '/modules/PaginationComponent.js';
import SearchBarComponent from '/modules/SearchBarComponent.js';
import ContextMenuComponent from '/modules/ContextMenuComponent.js';
import createModuleMetaEditors from '/modules/ModuleMetaEditors.js';
import StarRatingComponent from '/modules/StarRating.js';

// Create a closed scope to avoid any variable collisions  
(function() {
  //// CONSTANTS AND VARIABLES
  let num_files_on_page = 20;

  //// BEFORE PAGE LOADED
  // read page number from the URL ?page=1
  const urlParams = new URLSearchParams(window.location.search);

  let pageParam = parseInt(urlParams.get('page'));
  let page = (!pageParam || pageParam < 1) ? 1 : pageParam;
  // let text_query = urlParams.get('text_query') || '';

  let path = urlParams.get('path') || '';
  // text_query = decodeURIComponent(text_query);
  path = decodeURIComponent(path);
  console.log('path', path);

  function renderVideoPreview(fileData) {
    const videoPreviewContainer = document.createElement('div');
    videoPreviewContainer.className = 'video-preview-container';
    videoPreviewContainer.style.aspectRatio = '16 / 9';
    videoPreviewContainer.style.display = 'flex';
    videoPreviewContainer.style.justifyContent = 'center';
    videoPreviewContainer.style.alignItems = 'center';
    videoPreviewContainer.style.overflow = 'hidden'; // Ensure image doesn't overflow

    const showFallbackIcon = () => {
      videoPreviewContainer.innerHTML = '';
      videoPreviewContainer.classList.add('has-background-light');
      const icon = document.createElement('i');
      icon.className = 'fas fa-film fa-3x has-text-grey';
      videoPreviewContainer.appendChild(icon);
    };

    if (fileData.file_info && fileData.file_info.preview_path) {
      const image = document.createElement('img');
      image.src = '/files/' + fileData.file_info.preview_path; // Use preview_path
      image.style.maxWidth = '100%';
      image.style.maxHeight = '100%';
      image.style.objectFit = 'contain';
      image.onerror = showFallbackIcon;
      videoPreviewContainer.appendChild(image);
    } else {
      // No sidecar preview available (e.g. read-only media mount)
      showFallbackIcon();
    }
    return videoPreviewContainer;
  }

  // Shared by the tile and by rating from the player, which updates the tile.
  function userRatingHtml(fileData) {
    const rating = fileData.file_info.user_rating;
    return `<b>User rating:</b>&nbsp;${rating !== null && rating !== undefined ? rating.toFixed(1) : 'N/A'}`;
  }

  function renderCustomData(fileData) {
    const dataContainer = document.createElement('div');
    dataContainer.className = 'file-custom-data';
    dataContainer.style.wordBreak = 'break-word';

    // Search matching scores
    if (fileData.search_score !== null && fileData.search_score !== undefined) {
        const searchScoresElement = document.createElement('p');
        searchScoresElement.className = 'file-info file-search-scores';
        searchScoresElement.innerHTML = `<b>Search Score:</b>&nbsp;${(fileData.search_score || 0).toFixed(3)}`;
        dataContainer.appendChild(searchScoresElement);
    }
    
    // File Path
    const filePathElement = document.createElement('p');
    filePathElement.className = 'file-info file-path';
    const pathLabel = document.createElement('b');
    pathLabel.textContent = 'Path:';
    filePathElement.appendChild(pathLabel);
    filePathElement.appendChild(document.createTextNode('\u00A0' + (fileData.file_path || '')));
    dataContainer.appendChild(filePathElement);

    // Hash (only show when provided by backend)
    if (fileData.hash) {
      const hashElement = document.createElement('p');
      hashElement.className = 'file-info file-hash';
      hashElement.innerHTML = `<b>Hash:</b>&nbsp;${fileData.hash}`;
      dataContainer.appendChild(hashElement);
    }

    // User Rating
    const userRatingElement = document.createElement('p');
    userRatingElement.className = 'file-info file-user-rating';
    userRatingElement.innerHTML = userRatingHtml(fileData);
    dataContainer.appendChild(userRatingElement);

    // Model Rating
    const modelRatingElement = document.createElement('p');
    modelRatingElement.className = 'file-info file-model-rating';
    const _videoModelRating = fileData.file_info.model_rating !== null ? fileData.file_info.model_rating.toFixed(1) : null;
    const staleIcon = '<i class="fa-regular fa-circle-question" style="opacity:0.6;" title="Rated by a previous model version, pending background update"></i>';
    const pendingIcon = '<i class="fa-regular fa-circle-question" style="opacity:0.5;" title="Waiting to be rated by the model"></i>';
    let _videoRatingHtml;
    if (_videoModelRating !== null) {
      const numHtml = fileData.file_info.rating_is_stale ? `<span style="opacity:0.6">${_videoModelRating}</span>` : _videoModelRating;
      _videoRatingHtml = numHtml + (fileData.file_info.rating_is_stale ? ' ' + staleIcon : '');
    } else {
      _videoRatingHtml = 'N/A ' + pendingIcon;
    }
    modelRatingElement.innerHTML = `<b>Model rating:</b>&nbsp;${_videoRatingHtml}`;
    dataContainer.appendChild(modelRatingElement);

    // File Size
    const fileSizeElement = document.createElement('p');
    fileSizeElement.className = 'file-info file-size';
    fileSizeElement.innerHTML = `<b>Size:</b>&nbsp;${fileData.file_size}`;
    dataContainer.appendChild(fileSizeElement);

    // Length
    const lengthElement = document.createElement('p');
    lengthElement.className = 'file-info file-length';
    lengthElement.innerHTML = `<b>Length:</b>&nbsp;${fileData.file_info.length}`;
    dataContainer.appendChild(lengthElement);
    
    // Last Played
    const lastPlayedElement = document.createElement('p');
    lastPlayedElement.className = 'file-info file-last-played';
    lastPlayedElement.innerHTML = `<b>Last Played:</b>&nbsp;${fileData.file_info.last_played}`;
    dataContainer.appendChild(lastPlayedElement);

    return dataContainer;
  }

  const { openMetaEditor: openMetaEditorForFile, openFullDescription: openFullDescriptionForFile } = createModuleMetaEditors(socket, 'videos');

  // Create context menu for file items
  const ctxMenu = new ContextMenuComponent();
  function createContextMenuForFile(fileData, event) {
    ctxMenu.show(event.pageX, event.pageY, [
      {
        label: 'Open in new tab',
        action: () => {
          window.open('files/'+fileData.file_path, '_blank');
        }
      },
      {
        label: 'Edit internal metadata',
        action: () => {
          alert('Not yet implemented action: "Edit internal metadata"');
        }
      },
      {
        label: 'Edit .meta file',
        icon: 'fas fa-file-pen',
        action: () => { openMetaEditorForFile(fileData); }
      },
      {
        label: 'Show full search description',
        icon: 'fas fa-info-circle',
        action: () => {
          openFullDescriptionForFile(fileData);
        }
      },
      { type: 'divider'},
      {
        label: 'Rename',
        icon: 'fas fa-edit',
        action: () => {
          alert('Not yet implemented action: "Rename"');
        }
      },
      {
        label: 'Move to...',
        icon: 'fas fa-file-import',
        action: () => {
          alert('Not yet implemented action: "Move to..."');
        }
      },
      { label: 'Delete',
        icon: 'fas fa-trash',
        action: () => {
          alert('Not yet implemented action: "Delete"');
        }
      }
    ]);
  }

  //// AFTER PAGE LOADED
  $(document).ready(function() {
    let paginationComponent;

    const modal = document.getElementById('video-modal');
    const openBtn = document.getElementById('open-video-modal');
    const closeBtn = modal.querySelector('.modal-close');
    const modalBg = modal.querySelector('.modal-background');
    const video = document.getElementById('modal-video-player');

    // Remote folders disable 'semantic-content' (it would force-download
    // unknown content). The empty path ('All Files') is a mix of local and
    // remote, so the mode stays available there — non-local files are
    // filtered out at search time on the backend.
    const isFolderRemoteOnly = path !== '' && path !== '/' && !path.startsWith('osfs://');
    const enableModes = isFolderRemoteOnly
      ? ['file-name', 'semantic-metadata']
      : ['file-name', 'semantic-content', 'semantic-metadata'];

    // Instantiate SearchBarComponent
    const searchBar = new SearchBarComponent({
      container: '#search_bar_container',
      enableModes: enableModes,
      showOrder: true,
      showTemperature: true,
      temperatures: [0, 0.2, 1, 2],
      keywords: ['recommendation',  'random', 'rating'],
      autoSyncUrl: true,
      ensureDefaultsInUrl: true,
    });

    const search_state = searchBar.getState();

    // Bumped by every new play request and by closing the player, so a stream
    // that finishes starting after it was superseded is dropped, not played.
    let playRequest = 0;

    // Tell the server to kill the current stream's FFmpeg and remove its files.
    const stopCurrentStream = () => {
      const streamId = window.currentStreamId;
      if (!streamId) return;
      window.currentStreamId = null;
      socket.emit('emit_videos_page_stop_streaming', streamId, (response) => {
        console.log('Stream cleanup response:', response);
      });
    };

    // The player's own controls: previous / next on its sides, hidden at the
    // ends of the page, and the rating of whatever is playing.
    const prevBtn = document.getElementById('video_prev_btn');
    const nextBtn = document.getElementById('video_next_btn');
    const ratingElement = document.getElementById('video_modal_rating');

    const showNowPlaying = (index, fileData) => {
      const count = (window.videoPlaylist || []).length;
      prevBtn.toggleAttribute('disabled', index <= 0);
      nextBtn.toggleAttribute('disabled', index >= count - 1);
      // Names the video in the system's media controls, where those keys show it.
      if ('mediaSession' in navigator) {
        navigator.mediaSession.metadata = new MediaMetadata({ title: fileData.base_name });
      }

      // As in the music player: the user's rating, or the model's until then.
      const info = fileData.file_info;
      const starRating = new StarRatingComponent({
        initialRating: info.user_rating ?? info.model_rating ?? null,
        callback: (rating) => {
          socket.emit('emit_set_file_rating', { file_path: fileData.file_path, rating: rating });
          info.user_rating = rating;
          const tileRating = document.querySelector(
            `[data-file-path="${CSS.escape(fileData.file_path)}"] .file-user-rating`);
          if (tileRating) tileRating.innerHTML = userRatingHtml(fileData);
        },
      });
      starRating.isUserRated = info.user_rating != null;
      ratingElement.replaceChildren(starRating.issueNewHtmlComponent({
        containerType: 'span', size: 24, isActive: true,
      }));
    };

    // Plays window.videoPlaylist[index]. Clicking a tile, the previous/next
    // buttons and moving on when a video ends all come through here: the
    // end-of-video path used to have its own copy, which never stopped the
    // stream it left behind.
    const playVideoAt = (index) => {
      const fileData = (window.videoPlaylist || [])[index];
      if (!fileData) return;
      window.currentVideoIndex = index;
      const request = ++playRequest;
      showNowPlaying(index, fileData);

      // A fresh player for every video: a reused one could replay what it still
      // had buffered from the last.
      if (window.currentHls) {
        window.currentHls.destroy();
        window.currentHls = null;
      }
      stopCurrentStream();

      socket.emit('emit_videos_page_start_streaming', fileData.file_path, (response) => {
        if (!response || !response.stream_url) return;
        if (request !== playRequest) {
          socket.emit('emit_videos_page_stop_streaming', response.stream_id);
          return;
        }
        // Store the stream ID for cleanup later
        window.currentStreamId = response.stream_id;
        // Emit event to update last_played timestamp for the video
        socket.emit('emit_videos_page_video_start_playing', fileData.file_path);

        // Let the browser start the video by itself once it has data, on top of
        // the play() below: a play() that lands before an internal reload of
        // the element (hls.js recovering from an error) is cancelled by it.
        video.autoplay = true;

        // Use an HLS.js player
        if (Hls.isSupported()) {
          const hls = new Hls({
            maxBufferLength: 60,           // Increase buffer length for smoother playback
            maxMaxBufferLength: 120,        // Maximum buffer size during seeking
            enableWorker: true,            // Use web workers for better performance
            lowLatencyMode: false,         // Disable low latency for stability
            backBufferLength: 60,          // Keep 60 seconds of past video in buffer
            nudgeMaxRetry: 10,             // More retries when playback stalls
            maxFragLookUpTolerance: 1.0,   // More tolerance for finding fragments
            maxLoadingDelay: 4,            // Wait longer for segments to load
            manifestLoadingMaxRetry: 6,    // More retries for manifest loading
            levelLoadingMaxRetry: 6,       // More retries for playlist loading
            fragLoadingMaxRetry: 6,        // More retries for fragment loading
            startFragPrefetch: true,       // Start fetching next fragment early
            testBandwidth: false           // Don't do bandwidth testing (more stable)
          });
          window.currentHls = hls;
          // Add event listeners for better debugging
          hls.on(Hls.Events.ERROR, function(event, data) {
            console.error('HLS error:', data);
            if (data.fatal) {
              console.error('Fatal error:', data.type, data.details);
              if (data.type === Hls.ErrorTypes.NETWORK_ERROR) {
                console.log('Trying to recover from network error');
                hls.startLoad();
              } else if (data.type === Hls.ErrorTypes.MEDIA_ERROR) {
                console.log('Trying to recover from media error');
                hls.recoverMediaError();
              }
            }
          });
          hls.on(Hls.Events.MANIFEST_PARSED, function() {
            console.log('HLS manifest loaded successfully');
            // Reset the video position to 0 before playing
            video.currentTime = 0;
            // Play after a slight delay to ensure proper initialization
            setTimeout(() => {
              video.currentTime = 0; // Reset again just to be sure
              video.play().catch(err => console.log('Auto-play prevented:', err));
            }, 100);
          });
          hls.on(Hls.Events.FRAG_LOADING, function() { /* document.getElementById('loading-indicator').style.display = 'block'; */ });
          hls.on(Hls.Events.FRAG_LOADED, function() { /* document.getElementById('loading-indicator').style.display = 'none'; */ });
          // Load the source
          video.currentTime = 0;
          hls.loadSource(response.stream_url);
          hls.attachMedia(video);
        } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
          // Native HLS support (Safari)
          video.src = response.stream_url;
          video.addEventListener('loadedmetadata', () => video.play(), { once: true });
        } else {
          alert('Your browser does not support HLS streaming');
        }
      });
    };

    video.addEventListener('ended', () => {
      playVideoAt(window.currentVideoIndex + 1);
    });
    prevBtn.addEventListener('click', () => playVideoAt(window.currentVideoIndex - 1));
    nextBtn.addEventListener('click', () => playVideoAt(window.currentVideoIndex + 1));

    // The keyboard's previous / next track keys, as in the music module. Only
    // while the player is open, so a key press never starts a hidden video.
    if ('mediaSession' in navigator) {
      const step = (delta) => {
        if (modal.classList.contains('is-active')) playVideoAt(window.currentVideoIndex + delta);
      };
      navigator.mediaSession.setActionHandler('previoustrack', () => step(-1));
      navigator.mediaSession.setActionHandler('nexttrack', () => step(1));
    }

    // Request files from the main media folder
    // --- Folder View ---
    socket.emit('emit_videos_page_get_folders', {
        path: path, 
    }, (response) => { // event handler for folders
        console.log('emit_videos_page_get_folders', response);

        const folderView = new FolderViewComponent(response.folders, response.folder_path, false); // Disable context menu
        $('.menu').append(folderView.getDOMElement());
    });

    // --- File List ---
    let currentFilePath = null; // To store currently opened file path
    socket.emit('emit_videos_page_get_files', {
      path: path, 
      pagination: (page-1)*num_files_on_page, 
      limit: num_files_on_page,
      text_query: search_state.text_query,
      seed: search_state.seed,
      mode: search_state.mode,
      order: search_state.order,
      temperature: search_state.temperature,
    }, (response) => {
        console.log('emit_text_page_show_files', response);
        window.videoPlaylist = response.files_data;

        // Update or Initialize FileGridComponent
        const fileGridComponent = new FileGridComponent({
            containerId: '#videos_files_grid_container', // Use the new container ID
            filesData: response.files_data,
            renderPreviewContent: renderVideoPreview, // Pass the preview function
            renderCustomData: renderCustomData, // No custom data rendering for now
            handleFileClick: handleFileClickAction,
            minTileWidth: '22rem', // Minimum width for each tile
            onContextMenu: createContextMenuForFile,
            onMetaOpen: openMetaEditorForFile,
        });

        // Update or Initialize Pagination Component
        const paginationContainer = $('.pagination.is-rounded.level-left.mb-0 .pagination-list'); // Select pagination container
        const urlParams = new URLSearchParams(window.location.search); // Get URL parameters for pattern
        const urlPattern = `?${urlParams.toString()}`;

        if (!paginationComponent) { // Instantiate PaginationComponent if it doesn't exist yet
            paginationComponent = new PaginationComponent({
                containerId: paginationContainer.closest('.pagination').get(0), // Pass the pagination nav element
                currentPage: page,
                totalPages: Math.ceil(response["total_files"] / num_files_on_page),
                urlPattern: urlPattern,
            });
        } else { // Update existing PaginationComponent
            paginationComponent.updatePagination(page, Math.ceil(response["total_files"] / num_files_on_page));
        }

        // Close modal functions
        const closeModal = () => {
          modal.classList.remove('is-active');
          // A stream still starting must not begin playing behind a closed player
          playRequest++;

          // 1. Stop video playback
          video.pause();
          video.autoplay = false;

          // 2. Destroy HLS player if it exists
          if (window.currentHls) {
            window.currentHls.destroy();
            window.currentHls = null;
          }
          
          // 3. Clear video source
          video.src = '';
          video.load();
          
          // 4. Hide loading indicator if visible
          if (document.getElementById('loading-indicator')) {
            document.getElementById('loading-indicator').style.display = 'none';
          }
          
          // 5. Notify server to stop transcoding and clean up resources
          stopCurrentStream();
        };

        // Close when X button clicked
        closeBtn.addEventListener('click', closeModal);
        
        // Close when clicking outside the modal
        modalBg.addEventListener('click', closeModal);
    });

    const handleFileClickAction = (fileData) => {
        modal.classList.add('is-active');
        // By file_path: files no longer carry a hash, and matching on the
        // missing field found the first video on the page every time.
        playVideoAt((window.videoPlaylist || []).findIndex(f => f.file_path === fileData.file_path));
    }
        
    // Display current search status
    socket.on('emit_show_search_status', (status) => {
      $('.image-search-status').text(status);
    });

    // Servers modal
    $('#open_servers_modal_btn').click(() => {
      $('#servers_modal').addClass('is-active');
      socket.emit('emit_videos_page_get_server_subscriptions');
    });
    $(document).on('click', '.modal-close-action', function() {
      $(this).closest('.modal').removeClass('is-active');
    });
    $('#subscribe_server_btn').click(() => {
      const url = $('#server_url_input').val().trim();
      const remote_path = $('#server_remote_path_input').val().trim();
      if (!url) { $('#servers_modal_status').text('Please enter a server URL.'); return; }
      $('#servers_modal_status').text('Connecting...');
      socket.emit('emit_videos_page_subscribe_to_server', { url, remote_path }, (resp) => {
        if (resp && resp.error) {
          $('#servers_modal_status').text('Error: ' + resp.error);
        } else {
          $('#servers_modal_status').text('Connected! Syncing...');
          socket.emit('emit_videos_page_get_server_subscriptions');
        }
      });
    });
    socket.on('emit_videos_page_show_server_subscriptions', (subs) => {
      const container = $('#servers_list');
      container.empty();
      if (!subs || subs.length === 0) {
        container.append('<p class="has-text-grey">No servers connected.</p>');
        return;
      }
      subs.forEach(s => {
        const lastSynced = s.last_synced ? new Date(s.last_synced * 1000).toLocaleString() : 'Never';
        container.append(`<div class="box mb-2"><b>${s.folder_name}</b> &mdash; ${s.url}<br><small>Paths: ${(s.remote_paths||[]).join(', ')||'/'} &bull; Files: ${s.total_files} &bull; Last synced: ${lastSynced}</small><br><button class="button is-small is-info mt-1 mr-1" data-sync-folder="${s.folder_name}">Sync now</button><button class="button is-small is-danger mt-1" data-unsub-folder="${s.folder_name}">Disconnect</button></div>`);
      });
    });
    $(document).on('click', '[data-sync-folder]', function() {
      socket.emit('emit_videos_page_sync_server', { folder_name: $(this).data('sync-folder') });
    });
    $(document).on('click', '[data-unsub-folder]', function() {
      const fn = $(this).data('unsub-folder');
      if (confirm('Disconnect from ' + fn + '?')) {
        socket.emit('emit_videos_page_unsubscribe_server', { folder_name: fn }, () => {
          socket.emit('emit_videos_page_get_server_subscriptions');
        });
      }
    });
  })

  //// RESPONDS TO SOCKET EVENTS
  //socket.on('emit_music_page_add_radio_state', (state) => {
  //  add_radio_state(state)
  //});
})();