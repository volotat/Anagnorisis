import FolderViewComponent from '/modules/FolderViewComponent.js';
import FileGridComponent from '/modules/FileGridComponent.js';
import PaginationComponent from '/modules/PaginationComponent.js';
import SearchBarComponent from '/modules/SearchBarComponent.js';
import ContextMenuComponent from '/modules/ContextMenuComponent.js';
import createModuleMetaEditors from '/modules/ModuleMetaEditors.js';

(function () {
  const PAGE_LIMIT = 24;
  const IS_ADMIN = !!(window.ANAGNORISIS_USER && window.ANAGNORISIS_USER.isAdmin);
  const CAN_WRITE = !!(window.ANAGNORISIS_USER && window.ANAGNORISIS_USER.canWriteFiles);
  const CAN_EDIT_META = !!(window.ANAGNORISIS_USER && window.ANAGNORISIS_USER.canEditMeta);

  // ── URL state ──────────────────────────────────────────────────────────
  const urlParams = new URLSearchParams(window.location.search);
  const pageParam = parseInt(urlParams.get('page'), 10);
  const page = (!pageParam || pageParam < 1) ? 1 : pageParam;
  const path = decodeURIComponent(urlParams.get('path') || '');
  const activeMediaType = (urlParams.get('media_type') || 'all').toLowerCase();

  // ── Multi-select state (Admin write actions) ───────────────────────────
  let selectedFiles = [];
  let lastActivatedCheckbox = null;

  function updateSelectionBar() {
    const bar = document.getElementById('files_actions');
    const counter = document.getElementById('selected_files_counter');
    if (!bar || !counter) return;
    if (selectedFiles.length > 0) {
      counter.textContent = `${selectedFiles.length} file${selectedFiles.length === 1 ? '' : 's'} selected`;
      bar.style.display = 'block';
    } else {
      bar.style.display = 'none';
    }
  }

  function selectCheckbox(checkbox, isChecked) {
    checkbox.checked = isChecked;
    const filePath = checkbox.dataset.filePath;
    if (isChecked) {
      if (!selectedFiles.includes(filePath)) selectedFiles.push(filePath);
    } else {
      selectedFiles = selectedFiles.filter((p) => p !== filePath);
    }
  }

  // ── URL helper (safely encodes '#', '?', '%' in VFS file paths) ────────
  function buildServeUrl(vfsPath, download = false) {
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

  function openFileInNewTab(fileData) {
    const url = buildServeUrl(fileData.file_path, false);
    window.open(url, '_blank', 'noopener,noreferrer');
  }

  function downloadFile(fileData) {
    const a = document.createElement('a');
    a.href = buildServeUrl(fileData.file_path, true);
    a.download = fileData.base_name || '';
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function formatDisplayFolder(vfsPath) {
    if (!vfsPath) return '';
    // Strip scheme prefix (e.g. osfs://) and filename to show a concise parent path
    const stripped = vfsPath.replace(/^[a-zA-Z0-9+.-]+:\/\//, '');
    const lastSlash = stripped.lastIndexOf('/');
    return lastSlash > 0 ? stripped.slice(0, lastSlash) : '/';
  }

  function pickIconClass(mediaType, ext) {
    if (mediaType === 'audio') return 'fas fa-music fa-3x has-text-info';
    if (mediaType === 'videos') return 'fas fa-film fa-3x has-text-link';
    if (mediaType === 'text') return 'fas fa-file-lines fa-3x has-text-primary';
    if (mediaType === 'images') return 'fas fa-image fa-3x has-text-success';
    if (mediaType === 'documents') {
      if (ext === '.pdf') return 'fas fa-file-pdf fa-3x has-text-danger';
      if (ext === '.epub') return 'fas fa-book fa-3x has-text-warning';
      return 'fas fa-file-word fa-3x has-text-link';
    }
    if (['.zip', '.tar', '.gz', '.7z', '.rar', '.xz', '.bz2'].includes(ext)) {
      return 'fas fa-file-zipper fa-3x has-text-warning';
    }
    if (['.py', '.js', '.ts', '.json', '.yaml', '.yml', '.sh', '.css', '.c', '.cpp', '.rs', '.go'].includes(ext)) {
      return 'fas fa-file-code fa-3x has-text-info';
    }
    if (['.csv', '.tsv', '.xls', '.xlsx', '.ods'].includes(ext)) {
      return 'fas fa-file-excel fa-3x has-text-success';
    }
    return 'fas fa-file fa-3x has-text-grey';
  }

  function typeTagMeta(mediaType) {
    const map = {
      images:    { label: 'Image',    cls: 'is-success is-light' },
      audio:     { label: 'Audio',    cls: 'is-info is-light' },
      videos:    { label: 'Video',    cls: 'is-link is-light' },
      text:      { label: 'Text',     cls: 'is-primary is-light' },
      documents: { label: 'Document', cls: 'is-warning is-light' },
      other:     { label: 'File',     cls: 'is-light' },
    };
    return map[mediaType] || map.other;
  }

  // ── Shared MetaEditor & ContextMenu ────────────────────────────────────
  const { openMetaEditor, openFullDescription } = createModuleMetaEditors(socket, 'files');
  const ctxMenu = new ContextMenuComponent();

  function createContextMenu(fileData, event) {
    const info = fileData.file_info || {};
    const mediaType = info.media_type || 'other';
    const items = [
      {
        label: 'Open in new tab',
        icon: 'fas fa-up-right-from-square',
        action: () => openFileInNewTab(fileData),
      },
      {
        label: 'Download',
        icon: 'fas fa-download',
        action: () => downloadFile(fileData),
      },
    ];

    if (['images', 'audio', 'videos', 'text'].includes(mediaType)) {
      items.push({
        label: 'Find similar',
        icon: 'fas fa-magnifying-glass',
        action: () => {
          const p = new URLSearchParams(window.location.search);
          p.set('text_query', fileData.file_path);
          p.set('mode', 'semantic-content');
          p.set('page', '1');
          window.location.search = p.toString();
        },
      });
    }

    items.push({ type: 'divider' });
    items.push({
      label: CAN_EDIT_META ? 'Edit .meta file' : 'View .meta file',
      icon: 'fas fa-file-pen',
      action: () => openMetaEditor(fileData),
    });
    items.push({
      label: 'Show full search description',
      icon: 'fas fa-info-circle',
      action: () => openFullDescription(fileData),
    });

    if (CAN_WRITE) {
      items.push({ type: 'divider' });
      items.push({
        label: 'Move file...',
        icon: 'fas fa-folder-open',
        action: () => {
          selectedFiles = [fileData.file_path];
          updateSelectionBar();
          document.getElementById('move_files_modal')?.classList.add('is-active');
        },
      });
    }

    ctxMenu.show(event.pageX, event.pageY, items);
  }

  // ── Card preview rendering (XSS-safe DOM creation) ─────────────────────
  function renderFilePreview(fileData) {
    const info = fileData.file_info || {};
    const mediaType = info.media_type || 'other';
    const ext = info.extension || '';

    if (mediaType === 'images') {
      const img = document.createElement('img');
      img.src = buildServeUrl(fileData.file_path, false);
      img.alt = fileData.base_name || '';
      img.loading = 'lazy';
      img.style.maxWidth = '100%';
      img.style.maxHeight = '100%';
      img.style.objectFit = 'contain';
      return img;
    }

    if (mediaType === 'videos' && info.preview_path) {
      const wrap = document.createElement('div');
      wrap.style.cssText = 'position:relative; width:100%; height:100%; display:flex; align-items:center; justify-content:center;';
      const img = document.createElement('img');
      img.src = buildServeUrl(info.preview_path, false);
      img.alt = fileData.base_name || '';
      img.loading = 'lazy';
      img.style.maxWidth = '100%';
      img.style.maxHeight = '100%';
      img.style.objectFit = 'contain';
      wrap.appendChild(img);

      const badge = document.createElement('span');
      badge.className = 'files-video-play-badge';
      badge.innerHTML = '<i class="fas fa-play"></i>';
      wrap.appendChild(badge);
      return wrap;
    }

    if (mediaType === 'text' && info.preview_text) {
      const pre = document.createElement('div');
      pre.className = 'files-text-snippet';
      pre.textContent = info.preview_text;
      return pre;
    }

    // Icon + extension badge card for audio, videos without preview, documents, and other files
    const box = document.createElement('div');
    box.className = 'files-type-icon-box';

    const icon = document.createElement('i');
    icon.className = pickIconClass(mediaType, ext);
    box.appendChild(icon);

    if (ext) {
      const extBadge = document.createElement('span');
      extBadge.className = 'files-ext-badge';
      extBadge.textContent = ext.replace(/^\./, '');
      box.appendChild(extBadge);
    }

    if (mediaType === 'audio' && (info.artist || info.length)) {
      const sub = document.createElement('div');
      sub.className = 'is-size-7 has-text-grey';
      sub.textContent = [info.artist, info.length].filter(Boolean).join(' · ');
      box.appendChild(sub);
    }

    return box;
  }

  // ── Card metadata rendering (XSS-safe DOM creation) ────────────────────
  function renderCustomData(fileData) {
    const info = fileData.file_info || {};
    const mediaType = info.media_type || 'other';
    const wrap = document.createElement('div');
    wrap.className = 'p-2';

    // Top row: type tag + search score (if present)
    const topRow = document.createElement('div');
    topRow.className = 'is-flex is-align-items-center is-justify-content-space-between mb-1';
    const tagInfo = typeTagMeta(mediaType);
    const typeTag = document.createElement('span');
    typeTag.className = 'tag is-small ' + tagInfo.cls;
    typeTag.textContent = tagInfo.label;
    topRow.appendChild(typeTag);

    if (fileData.search_score !== null && fileData.search_score !== undefined) {
      const scoreSpan = document.createElement('span');
      scoreSpan.className = 'is-size-7 has-text-grey';
      scoreSpan.textContent = `Score: ${Number(fileData.search_score).toFixed(3)}`;
      topRow.appendChild(scoreSpan);
    }
    wrap.appendChild(topRow);

    // Filename
    const nameEl = document.createElement('p');
    nameEl.className = 'files-card-name is-size-6';
    nameEl.textContent = fileData.base_name || fileData.file_path;
    nameEl.title = fileData.base_name || fileData.file_path;
    wrap.appendChild(nameEl);

    // Folder path
    const folderEl = document.createElement('p');
    folderEl.className = 'files-card-path mb-2';
    folderEl.textContent = formatDisplayFolder(fileData.file_path);
    folderEl.title = fileData.file_path;
    wrap.appendChild(folderEl);

    // Read-only User Rating display (setting ratings directly from the grid is
    // intentionally disabled to avoid accidental ratings)
    const userRatingRow = document.createElement('p');
    userRatingRow.className = 'is-size-7 mb-1';
    const userRatingB = document.createElement('b');
    userRatingB.textContent = 'User rating: ';
    userRatingRow.appendChild(userRatingB);
    if (info.user_rating !== null && info.user_rating !== undefined) {
      const valSpan = document.createElement('span');
      valSpan.className = 'has-text-link has-text-weight-semibold';
      valSpan.textContent = `${Number(info.user_rating).toFixed(2)}/10`;
      userRatingRow.appendChild(valSpan);
    } else {
      const naSpan = document.createElement('span');
      naSpan.className = 'has-text-grey';
      naSpan.textContent = 'N/A';
      userRatingRow.appendChild(naSpan);
    }
    wrap.appendChild(userRatingRow);

    // Model rating
    const modelRow = document.createElement('p');
    modelRow.className = 'is-size-7';
    const modelB = document.createElement('b');
    modelB.textContent = 'Model rating: ';
    modelRow.appendChild(modelB);

    if (info.model_rating !== null && info.model_rating !== undefined) {
      const valSpan = document.createElement('span');
      valSpan.textContent = `${Number(info.model_rating).toFixed(2)}/10`;
      if (info.rating_is_stale) {
        valSpan.style.opacity = '0.6';
      }
      modelRow.appendChild(valSpan);
      if (info.rating_is_stale) {
        const icon = document.createElement('i');
        icon.className = 'fa-regular fa-circle-question ml-1';
        icon.style.opacity = '0.6';
        icon.title = 'Rated by a previous model version, pending background update';
        modelRow.appendChild(icon);
      }
    } else {
      modelRow.appendChild(document.createTextNode('N/A '));
      const icon = document.createElement('i');
      icon.className = 'fa-regular fa-circle-question';
      icon.style.opacity = '0.5';
      icon.title = 'Waiting to be rated by the model';
      modelRow.appendChild(icon);
    }
    wrap.appendChild(modelRow);

    // File size + optional resolution / length
    const metaRow = document.createElement('p');
    metaRow.className = 'is-size-7 has-text-grey mt-1';
    const parts = [fileData.file_size];
    if (info.resolution) parts.push(info.resolution);
    if (info.length) parts.push(info.length);
    metaRow.textContent = parts.filter(Boolean).join(' · ');
    wrap.appendChild(metaRow);

    return wrap;
  }

  // ── Card action row (Download button + Admin multi-select checkbox) ────
  function renderActions(fileData) {
    const row = document.createElement('div');
    row.className = 'is-flex is-align-items-center is-justify-content-space-between px-2 pb-2';
    row.addEventListener('click', (e) => e.stopPropagation());

    const dlBtn = document.createElement('button');
    dlBtn.type = 'button';
    dlBtn.className = 'button is-small is-light';
    dlBtn.title = 'Download file';
    dlBtn.innerHTML = '<span class="icon is-small"><i class="fas fa-download"></i></span>';
    dlBtn.addEventListener('click', () => downloadFile(fileData));
    row.appendChild(dlBtn);

    if (CAN_WRITE) {
      const label = document.createElement('label');
      label.className = 'b-checkbox checkbox is-medium mr-0';
      label.innerHTML = '<input type="checkbox" class="files-select-cb"><span class="check is-success"></span>';
      const cb = label.querySelector('input');
      cb.dataset.filePath = fileData.full_path;
      cb.addEventListener('click', (event) => {
        const checkboxes = Array.from(document.querySelectorAll('.files-select-cb'));
        if (event.shiftKey && lastActivatedCheckbox) {
          const start = checkboxes.indexOf(cb);
          const end = checkboxes.indexOf(lastActivatedCheckbox);
          const [lo, hi] = [Math.min(start, end), Math.max(start, end)];
          for (let i = lo; i <= hi; i++) {
            selectCheckbox(checkboxes[i], cb.checked);
          }
        } else {
          selectCheckbox(cb, cb.checked);
        }
        lastActivatedCheckbox = cb;
        updateSelectionBar();
      });
      row.appendChild(label);
    }

    return row;
  }

  // ── Page initialization ────────────────────────────────────────────────
  $(document).ready(function () {
    // 1. Search bar
    const searchBar = new SearchBarComponent({
      container: '#search_bar_container',
      enableModes: ['file-name', 'semantic-content', 'semantic-metadata'],
      showOrder: true,
      showTemperature: true,
      temperatures: [0, 0.2, 1, 2],
      keywords: ['recommendation', 'rating', 'file_size', 'random'],
      autoSyncUrl: true,
      ensureDefaultsInUrl: true,
    });
    const searchState = searchBar.getState();

    // 2. Media type filter pills
    document.querySelectorAll('#files_type_filters button[data-media-type]').forEach((btn) => {
      const typeVal = btn.dataset.mediaType;
      if (typeVal === activeMediaType) {
        btn.classList.add('is-info', 'is-selected');
      } else {
        btn.classList.add('is-light');
      }
      btn.addEventListener('click', () => {
        const p = new URLSearchParams(window.location.search);
        if (typeVal === 'all') {
          p.delete('media_type');
        } else {
          p.set('media_type', typeVal);
        }
        p.set('page', '1');
        window.location.search = p.toString();
      });
    });

    // 3. Folder sidebar (helper reused after adding/editing/removing remote servers)
    function loadFolderTree() {
      socket.emit('emit_files_page_get_folders', { path: path }, (response) => {
        if (!response || !response.folders) return;
        const treeMount = document.getElementById('files_folder_tree');
        if (!treeMount) return;
        treeMount.innerHTML = '';
        const folderView = new FolderViewComponent(response.folders, response.folder_path, true);
        treeMount.appendChild(folderView.getDOMElement());
      });
    }
    loadFolderTree();

    // 3b. Admin-only Remote Servers management modal
    if (IS_ADMIN) {
      const modal = document.getElementById('remote_servers_modal');
      const listEl = document.getElementById('remote_servers_list');
      const formTitleEl = document.getElementById('remote_server_form_title');
      const editingInput = document.getElementById('remote_server_editing_name');
      const nameInput = document.getElementById('remote_server_name_input');
      const urlInput = document.getElementById('remote_server_url_input');
      const urlHelpEl = document.getElementById('remote_server_url_help');
      const statusEl = document.getElementById('remote_servers_status');
      const saveBtn = document.getElementById('remote_server_save_btn');
      const saveLabel = document.getElementById('remote_server_save_label');
      const testBtn = document.getElementById('remote_server_test_btn');
      const cancelEditBtn = document.getElementById('remote_server_cancel_edit_btn');

      const DEFAULT_URL_HELP = 'Supported protocols: webdav://, webdavs://, sftp://, smb://, ftp://, ftps://, s3://.';

      function setServerStatus(message, kind = 'info') {
        if (!statusEl) return;
        statusEl.textContent = message || '';
        statusEl.className = 'is-size-7 mb-3 ' + (
          kind === 'danger' ? 'has-text-danger' :
          kind === 'success' ? 'has-text-success' :
          'has-text-grey'
        );
      }

      function resetServerForm() {
        if (editingInput) editingInput.value = '';
        if (nameInput) nameInput.value = '';
        if (urlInput) urlInput.value = '';
        if (formTitleEl) formTitleEl.textContent = 'Add Remote Server';
        if (saveLabel) saveLabel.textContent = 'Add Server';
        if (cancelEditBtn) cancelEditBtn.style.display = 'none';
        if (urlHelpEl) urlHelpEl.textContent = DEFAULT_URL_HELP;
      }

      function startEditServer(srv) {
        if (editingInput) editingInput.value = srv.name;
        if (nameInput) nameInput.value = srv.name;
        if (urlInput) urlInput.value = srv.display_url;
        if (formTitleEl) formTitleEl.textContent = `Edit Server: ${srv.name}`;
        if (saveLabel) saveLabel.textContent = 'Save Changes';
        if (cancelEditBtn) cancelEditBtn.style.display = '';
        if (urlHelpEl) {
          urlHelpEl.textContent = srv.has_credentials
            ? 'Credentials are masked. Leave the URL as-is to keep existing credentials, or paste a new full URL to replace them.'
            : DEFAULT_URL_HELP;
        }
        setServerStatus('');
        nameInput?.focus();
      }

      function renderServersList(servers) {
        if (!listEl) return;
        listEl.innerHTML = '';
        if (!servers || servers.length === 0) {
          const empty = document.createElement('p');
          empty.className = 'is-size-7 has-text-grey';
          empty.textContent = 'No servers configured.';
          listEl.appendChild(empty);
          return;
        }

        servers.forEach((srv) => {
          const box = document.createElement('div');
          box.className = 'box p-3 mb-2 is-flex is-align-items-center is-justify-content-space-between';
          box.style.gap = '0.75rem';

          const left = document.createElement('div');
          left.style.minWidth = '0';

          const titleRow = document.createElement('div');
          titleRow.className = 'is-flex is-align-items-center';
          titleRow.style.gap = '0.45rem';

          // Live availability status dot
          const dot = document.createElement('span');
          dot.style.cssText = 'display:inline-block; width:9px; height:9px; border-radius:50%; flex-shrink:0;';
          if (srv.is_available === true) {
            dot.style.backgroundColor = '#48c78e';
            dot.title = 'Online';
          } else if (srv.is_available === false) {
            dot.style.backgroundColor = '#f14668';
            dot.title = 'Offline / unreachable';
          } else {
            dot.style.backgroundColor = '#b5b5b5';
            dot.title = 'Status not checked yet';
          }
          titleRow.appendChild(dot);

          const strong = document.createElement('strong');
          strong.textContent = srv.name;
          titleRow.appendChild(strong);

          if (srv.is_local) {
            const tag = document.createElement('span');
            tag.className = 'tag is-light is-small';
            tag.textContent = 'Built-in';
            titleRow.appendChild(tag);
          }
          left.appendChild(titleRow);

          const urlP = document.createElement('p');
          urlP.className = 'is-size-7 is-family-monospace has-text-grey mt-1';
          urlP.style.wordBreak = 'break-all';
          urlP.textContent = srv.display_url;
          left.appendChild(urlP);
          box.appendChild(left);

          const actions = document.createElement('div');
          actions.className = 'buttons are-small mb-0';
          actions.style.flexShrink = '0';

          if (!srv.is_local) {
            const testOneBtn = document.createElement('button');
            testOneBtn.type = 'button';
            testOneBtn.className = 'button is-info is-light';
            testOneBtn.textContent = 'Test';
            testOneBtn.addEventListener('click', () => {
              setServerStatus(`Testing connection to "${srv.name}"...`, 'info');
              socket.emit('emit_files_page_test_server', { name: srv.name }, (resp) => {
                if (resp && resp.available) {
                  setServerStatus(`${srv.name}: ${resp.message}`, 'success');
                } else {
                  setServerStatus(`${srv.name}: ${(resp && resp.error) || 'Connection failed.'}`, 'danger');
                }
                fetchServersList();
                loadFolderTree();
              });
            });
            actions.appendChild(testOneBtn);

            const editBtn = document.createElement('button');
            editBtn.type = 'button';
            editBtn.className = 'button is-light';
            editBtn.textContent = 'Edit';
            editBtn.addEventListener('click', () => startEditServer(srv));
            actions.appendChild(editBtn);

            const rmBtn = document.createElement('button');
            rmBtn.type = 'button';
            rmBtn.className = 'button is-danger is-light';
            rmBtn.textContent = 'Remove';
            rmBtn.addEventListener('click', () => {
              if (!confirm(`Remove remote server "${srv.name}" from all modules?`)) return;
              socket.emit('emit_files_page_remove_server', { name: srv.name }, (resp) => {
                if (resp && resp.ok) {
                  if (editingInput && editingInput.value === srv.name) resetServerForm();
                  setServerStatus(`Removed server "${srv.name}".`, 'success');
                  renderServersList(resp.servers);
                  loadFolderTree();
                } else {
                  setServerStatus((resp && resp.error) || 'Failed to remove server.', 'danger');
                }
              });
            });
            actions.appendChild(rmBtn);
          }

          box.appendChild(actions);
          listEl.appendChild(box);
        });
      }

      function fetchServersList() {
        socket.emit('emit_files_page_list_servers', {}, (resp) => {
          if (resp && resp.ok) {
            renderServersList(resp.servers);
          } else {
            setServerStatus((resp && resp.error) || 'Could not load servers.', 'danger');
          }
        });
      }

      document.getElementById('open_remote_servers_modal_btn')?.addEventListener('click', () => {
        resetServerForm();
        setServerStatus('');
        modal?.classList.add('is-active');
        fetchServersList();
      });

      document.querySelectorAll('.remote-servers-close').forEach((el) => {
        el.addEventListener('click', () => modal?.classList.remove('is-active'));
      });

      cancelEditBtn?.addEventListener('click', () => {
        resetServerForm();
        setServerStatus('');
      });

      testBtn?.addEventListener('click', () => {
        const url = (urlInput?.value || '').trim();
        const editingName = (editingInput?.value || '').trim();
        if (!url) {
          setServerStatus('Enter a Server URL to test.', 'danger');
          return;
        }
        setServerStatus('Testing connection...', 'info');
        socket.emit('emit_files_page_test_server', { name: editingName, url }, (resp) => {
          if (resp && resp.available) {
            setServerStatus(resp.message || 'Connection successful.', 'success');
          } else {
            setServerStatus((resp && resp.error) || 'Connection failed.', 'danger');
          }
        });
      });

      saveBtn?.addEventListener('click', () => {
        const name = (nameInput?.value || '').trim();
        const url = (urlInput?.value || '').trim();
        const oldName = (editingInput?.value || '').trim();

        if (!name || !url) {
          setServerStatus('Both Server Name and Server URL are required.', 'danger');
          return;
        }

        if (oldName) {
          socket.emit('emit_files_page_update_server', { old_name: oldName, name, url }, (resp) => {
            if (resp && resp.ok) {
              resetServerForm();
              setServerStatus(`Updated server "${name}".`, 'success');
              renderServersList(resp.servers);
              loadFolderTree();
            } else {
              setServerStatus((resp && resp.error) || 'Failed to update server.', 'danger');
            }
          });
        } else {
          socket.emit('emit_files_page_add_server', { name, url }, (resp) => {
            if (resp && resp.ok) {
              resetServerForm();
              setServerStatus(`Added server "${name}".`, 'success');
              renderServersList(resp.servers);
              loadFolderTree();
            } else {
              setServerStatus((resp && resp.error) || 'Failed to add server.', 'danger');
            }
          });
        }
      });
    }

    // 4. Fetch files
    socket.emit('emit_files_page_get_files', {
      path: path,
      pagination: (page - 1) * PAGE_LIMIT,
      limit: PAGE_LIMIT,
      text_query: searchState.text_query,
      seed: searchState.seed,
      mode: searchState.mode,
      order: searchState.order,
      temperature: searchState.temperature,
      media_type_filter: activeMediaType,
    }, (response) => {
      if (!response) return;

      new FileGridComponent({
        containerId: '#files_grid_container',
        filesData: response.files_data || [],
        renderPreviewContent: renderFilePreview,
        renderCustomData: renderCustomData,
        renderActions: renderActions,
        handleFileClick: openFileInNewTab,
        minTileWidth: '16rem',
        onContextMenu: createContextMenu,
        onMetaOpen: openMetaEditor,
      });

      const totalPages = Math.ceil((response.total_files || 0) / PAGE_LIMIT);
      if (totalPages > 1) {
        const pattern = '?' + new URLSearchParams(window.location.search).toString();
        ['#files-pagination-top', '#files-pagination-bottom'].forEach((sel) => {
          new PaginationComponent({
            containerId: sel,
            currentPage: page,
            totalPages: totalPages,
            urlPattern: pattern,
          });
        });
      }
    });

    // 5. Status updates
    socket.on('emit_show_search_status', (status) => {
      document.querySelectorAll('.files-search-status').forEach((el) => {
        el.textContent = status;
      });
    });

    // 6. Admin-only Move / Delete modal controls
    document.getElementById('unselect_all_files')?.addEventListener('click', () => {
      document.querySelectorAll('.files-select-cb').forEach((cb) => { cb.checked = false; });
      selectedFiles = [];
      updateSelectionBar();
    });

    document.getElementById('move_selected_files')?.addEventListener('click', () => {
      if (selectedFiles.length === 0) return;
      document.getElementById('move_files_modal')?.classList.add('is-active');
    });

    document.getElementById('delete_selected_files')?.addEventListener('click', () => {
      if (selectedFiles.length === 0) return;
      if (!confirm(`Send ${selectedFiles.length} selected file(s) to trash?`)) return;
      socket.emit('emit_files_page_send_files_to_trash', selectedFiles, (resp) => {
        if (resp && resp.error) {
          alert(resp.error);
          return;
        }
        window.location.reload();
      });
    });

    document.querySelectorAll('#move_files_modal .modal-close-action').forEach((el) => {
      el.addEventListener('click', () => {
        document.getElementById('move_files_modal')?.classList.remove('is-active');
      });
    });

    document.querySelector('#move_files_modal .modal-confirm-action')?.addEventListener('click', () => {
      const target = (document.getElementById('move_target_folder_input')?.value || '').trim();
      if (!target) return;
      socket.emit('emit_files_page_move_files', {
        files: selectedFiles,
        target_folder: target,
      });
      document.getElementById('move_files_modal')?.classList.remove('is-active');
    });

    socket.on('emit_files_page_move_complete', (data) => {
      if (data && data.errors && data.errors.length > 0) {
        alert(`${data.message}\n\n${data.errors.join('\n')}`);
      }
      window.location.reload();
    });

    socket.on('emit_files_page_show_error', (data) => {
      if (data && data.message) alert(data.message);
    });
  });
})();
