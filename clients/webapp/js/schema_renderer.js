/**
 * clients/webapp/js/schema_renderer.js — Universal schema-driven page renderer
 * for the Anagnorisis desktop web client (`clients/webapp/`).
 *
 * Reads the declarative JSON schema injected as `window.ANAGNORISIS_MODULE_SCHEMA`
 * and automatically builds the entire module interface: sidebar, action modals,
 * folder tree, search bar, filter pills, grid/list/article cards, pagination,
 * multi-select batch bar, context menu, and viewer/player — with ZERO HTML or
 * JavaScript required inside `modules/<name>/`.
 */
import FolderViewComponent from './components/FolderViewComponent.js';
import FileGridComponent from './components/FileGridComponent.js';
import PaginationComponent from './components/PaginationComponent.js';
import SearchBarComponent from './components/SearchBarComponent.js';
import StarRatingComponent from './components/StarRating.js';
import ContextMenuComponent from './components/ContextMenuComponent.js';
import MetaEditor from './components/MetaEditor.js';
import createModuleMetaEditors from './components/ModuleMetaEditors.js';
import {
  openFormModal,
  openFileUploadModal,
  openRemoteServersModal,
  openRecrawlModal,
  openMoveFilesModal,
} from './modals.js';
import {
  buildServeUrl,
  createViewer,
  downloadFile,
  openFileInNewTab,
} from './viewers.js';
import { renderTrainingDashboard } from './train_dashboard.js';

// ── Capability helper ────────────────────────────────────────────────────────

function hasCapability(req) {
  const u = window.ANAGNORISIS_USER || {};
  if (!req || req === 'any') return true;
  if (req === 'admin') return Boolean(u.isAdmin);
  if (req === 'write') return Boolean(u.canWriteFiles);
  if (req === 'edit_meta') return Boolean(u.canEditMeta);
  return true;
}

// ── Formatting helpers ───────────────────────────────────────────────────────

function formatDisplayFolder(vfsPath) {
  if (!vfsPath) return '';
  const stripped = vfsPath.replace(/^[a-zA-Z0-9+.-]+:\/\//, '');
  const lastSlash = stripped.lastIndexOf('/');
  return lastSlash > 0 ? stripped.slice(0, lastSlash) : '/';
}

function timeAgo(isoString) {
  const diff = Math.floor((Date.now() - new Date(isoString)) / 1000);
  if (!Number.isFinite(diff)) return String(isoString);
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)}d ago`;
  if (diff < 86400 * 365) return `${Math.floor(diff / (86400 * 30))}mo ago`;
  return `${Math.floor(diff / (86400 * 365))}y ago`;
}

function pickAutoIconClass(mediaType, ext) {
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

function resizeCanvasImage(image, maxWidth, maxHeight) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  let width = image.width;
  let height = image.height;
  if (width > height) {
    if (width > maxWidth) { height *= maxWidth / width; width = maxWidth; }
  } else if (height > maxHeight) {
    width *= maxHeight / height; height = maxHeight;
  }
  canvas.width = Math.max(1, Math.round(width));
  canvas.height = Math.max(1, Math.round(height));
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  const reduced = new Image();
  reduced.src = canvas.toDataURL();
  return reduced;
}

function navigateParams(updates) {
  const p = new URLSearchParams(window.location.search);
  for (const [k, v] of Object.entries(updates)) {
    if (v === null || v === undefined || v === '') p.delete(k);
    else p.set(k, String(v));
  }
  window.location.search = p.toString();
}

// ── Main entry point ─────────────────────────────────────────────────────────

$(document).ready(function () {
  const schema = window.ANAGNORISIS_MODULE_SCHEMA;
  const rootEl = document.getElementById('schema-module-root');
  if (!schema || !rootEl) return;

  if (schema.page_type === 'training_dashboard') {
    renderTrainingDashboard({ rootEl, schema, socket });
    return;
  }

  renderMediaBrowser({ rootEl, schema, socket });
});

// ── Media Browser Renderer ───────────────────────────────────────────────────

function renderMediaBrowser({ rootEl, schema, socket }) {
  const events = schema.events || {};
  const sidebarSpec = schema.sidebar || {};
  const searchSpec = schema.search || {};
  const colSpec = schema.collection || {};
  const pageLimit = colSpec.page_size || 24;

  const urlParams = new URLSearchParams(window.location.search);
  const pageParam = parseInt(urlParams.get('page'), 10);
  const page = (!pageParam || pageParam < 1) ? 1 : pageParam;
  const path = decodeURIComponent(urlParams.get('path') || '');

  // Active declarative filter values from URL
  const activeFilters = {};
  for (const flt of (searchSpec.filters || [])) {
    const paramKey = flt.param || flt.id;
    activeFilters[flt.id] = (urlParams.get(paramKey) || flt.default || 'all').toLowerCase();
  }

  // Selection state
  const selSpec = colSpec.selection || {};
  const selectionEnabled = Boolean(selSpec.enabled && hasCapability(selSpec.requires));
  let selectedFiles = [];
  let lastActivatedCheckbox = null;

  // Build page skeleton
  const mainContainer = document.createElement('div');
  mainContainer.className = 'container is-fluid columns is-centered py-6 mb-6';

  const aside = document.createElement('aside');
  aside.className = 'column is-2 menu';

  const mainCol = document.createElement('div');
  mainCol.className = 'column';

  mainContainer.append(aside, mainCol);
  rootEl.appendChild(mainContainer);

  // ── Sidebar: label, capability-gated action buttons, folder tree, status ──
  if (sidebarSpec.label) {
    const lbl = document.createElement('p');
    lbl.className = 'menu-label';
    lbl.textContent = sidebarSpec.label;
    aside.appendChild(lbl);
  }

  const actionTriggerMap = {};
  let loadFolderTree = () => {};

  const triggerAction = (actionSpec, btnEl = null) => {
    if (!actionSpec || !hasCapability(actionSpec.requires)) return;
    if (actionSpec.kind === 'form_modal') {
      openFormModal(actionSpec, { socket });
    } else if (actionSpec.kind === 'file_upload_modal') {
      openFileUploadModal(actionSpec, { socket, triggerButton: btnEl });
    } else if (actionSpec.kind === 'remote_servers_panel') {
      openRemoteServersModal(actionSpec, { socket, onChanged: () => loadFolderTree() });
    }
  };

  for (const action of (sidebarSpec.actions || [])) {
    if (!hasCapability(action.requires)) continue;
    const btn = document.createElement('button');
    btn.type = 'button';
    const styleCls = action.style && action.style !== 'default' ? `is-${action.style}` : '';
    const sizeCls = action.size ? `is-${action.size}` : '';
    btn.className = `button ${styleCls} ${sizeCls} is-fullwidth mb-3`.trim();
    btn.dataset.actionId = action.id;
    if (action.icon) {
      btn.innerHTML = `<span class="icon is-small"><i class="fas fa-${action.icon}"></i></span>`;
      const span = document.createElement('span');
      span.textContent = action.label;
      btn.appendChild(span);
    } else {
      btn.textContent = action.label;
    }
    btn.addEventListener('click', () => triggerAction(action, btn));
    aside.appendChild(btn);
    actionTriggerMap[action.id] = { action, btn };
  }

  const folderTreeMount = document.createElement('div');
  folderTreeMount.id = 'schema_folder_tree';
  aside.appendChild(folderTreeMount);

  const sidebarStatusEl = document.createElement('p');
  sidebarStatusEl.className = 'help mt-3';
  sidebarStatusEl.style.minHeight = '1.2em';
  aside.appendChild(sidebarStatusEl);

  if (sidebarSpec.status_event) {
    socket.on(sidebarSpec.status_event, (data) => {
      sidebarStatusEl.textContent = (data && data.message) ? String(data.message) : '';
    });
  }

  // ── Main Column: Search bar, filter pills, pagination, collection ────────
  const searchMount = document.createElement('div');
  searchMount.id = 'search_bar_container';
  searchMount.className = 'mb-3';
  mainCol.appendChild(searchMount);

  // Declarative filter pill rows (e.g. media_type on Files)
  for (const flt of (searchSpec.filters || [])) {
    const bar = document.createElement('div');
    bar.className = 'buttons are-small mb-3';
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', flt.label || flt.id);

    const activeVal = activeFilters[flt.id];
    const paramKey = flt.param || flt.id;

    for (const opt of (flt.options || [])) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'button is-rounded ' + (opt.value === activeVal ? 'is-info is-selected' : 'is-light');
      btn.dataset.filterId = flt.id;
      btn.dataset.filterValue = opt.value;
      if (opt.icon) {
        btn.innerHTML = `<span class="icon is-small"><i class="fas fa-${opt.icon}"></i></span>`;
      }
      const span = document.createElement('span');
      span.textContent = opt.label || opt.value;
      btn.appendChild(span);

      btn.addEventListener('click', () => {
        navigateParams({
          [paramKey]: opt.value === (flt.default || 'all') ? null : opt.value,
          page: '1',
        });
      });
      bar.appendChild(btn);
    }
    mainCol.appendChild(bar);
  }

  // Top pagination & status
  const topLevel = document.createElement('nav');
  topLevel.className = 'level mt-4';
  topLevel.innerHTML = `
    <nav id="schema-pagination-top" class="pagination is-rounded level-left mb-0" role="navigation" aria-label="pagination">
      <ul class="pagination-list"></ul>
    </nav>
    <div class="level-right"><p class="schema-search-status has-text-grey is-size-7">...</p></div>
  `;
  mainCol.appendChild(topLevel);

  // Collection mount (module-scoped ID so Grid/List preference is stored per module)
  const gridContainerId = `schema_grid_${schema.name}`;
  const gridMount = document.createElement('div');
  gridMount.id = gridContainerId;
  mainCol.appendChild(gridMount);

  // Bottom pagination & status
  const bottomLevel = document.createElement('nav');
  bottomLevel.className = 'level mt-6';
  bottomLevel.innerHTML = `
    <nav id="schema-pagination-bottom" class="pagination is-rounded level-left mb-0" role="navigation" aria-label="pagination">
      <ul class="pagination-list"></ul>
    </nav>
    <div class="level-right"><p class="schema-search-status has-text-grey is-size-7"></p></div>
  `;
  mainCol.appendChild(bottomLevel);

  // ── Floating batch selection bar (when selection has visible batch actions) ─
  let selectionBar = null;
  let selectionCounter = null;
  const showFloatingBar = selectionEnabled && selSpec.show_floating_bar !== false &&
    (selSpec.batch_actions || []).some((a) => hasCapability(a.requires));

  if (showFloatingBar) {
    selectionBar = document.createElement('div');
    selectionBar.className = 'box block mb-0';
    selectionBar.id = 'files_actions';
    selectionBar.style.cssText = 'position: fixed; bottom: 1rem; left: 1rem; z-index: 30; display: none;';

    const counterField = document.createElement('div');
    counterField.className = 'field';
    selectionCounter = document.createElement('p');
    selectionCounter.className = 'has-text-centered';
    selectionCounter.textContent = '0 files selected';
    counterField.appendChild(selectionCounter);
    selectionBar.appendChild(counterField);

    for (const act of (selSpec.batch_actions || [])) {
      if (!hasCapability(act.requires)) continue;
      const f = document.createElement('div');
      f.className = 'field';
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `button is-${act.style || 'info'} is-fullwidth`;
      b.textContent = act.label;
      b.addEventListener('click', () => {
        if (selectedFiles.length === 0) return;
        if (act.id === 'move' && events.move_files) {
          openMoveFilesModal({ socket, moveEvent: events.move_files, files: selectedFiles });
        } else if (act.id === 'delete' && events.delete_files) {
          if (!confirm(`Send ${selectedFiles.length} selected file(s) to trash?`)) return;
          socket.emit(events.delete_files, selectedFiles, (resp) => {
            if (resp && resp.error) { alert(resp.error); return; }
            window.location.reload();
          });
        }
      });
      f.appendChild(b);
      selectionBar.appendChild(f);
    }

    const closeField = document.createElement('div');
    closeField.className = 'field';
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'button is-light is-fullwidth';
    closeBtn.textContent = 'Close';
    closeBtn.addEventListener('click', () => {
      document.querySelectorAll('.schema-select-cb').forEach((cb) => { cb.checked = false; });
      selectedFiles = [];
      updateSelectionBar();
    });
    closeField.appendChild(closeBtn);
    selectionBar.appendChild(closeField);
    rootEl.appendChild(selectionBar);
  }

  function updateSelectionBar() {
    if (!selectionBar || !selectionCounter) return;
    if (selectedFiles.length > 0) {
      selectionCounter.textContent = `${selectedFiles.length} file${selectedFiles.length === 1 ? '' : 's'} selected`;
      selectionBar.style.display = 'block';
    } else {
      selectionBar.style.display = 'none';
    }
  }

  function selectCheckbox(checkbox, isChecked) {
    checkbox.checked = isChecked;
    const fp = checkbox.dataset.filePath;
    if (isChecked) {
      if (!selectedFiles.includes(fp)) selectedFiles.push(fp);
    } else {
      selectedFiles = selectedFiles.filter((p) => p !== fp);
    }
  }

  // ── Shared MetaEditor, Summarize viewer, ContextMenu, & Viewer ───────────
  const metaName = (events.meta_prefix || '').replace(/^emit_/, '').replace(/_page$/, '') || schema.name;
  const { openMetaEditor, openFullDescription } = createModuleMetaEditors(socket, metaName);
  const ctxMenu = new ContextMenuComponent();

  const summarizeViewer = new MetaEditor({
    readOnly: true,
    api: { load(_fp, cb) { cb(''); }, save() {} },
  });

  function runSummarizeSelected() {
    if (selectedFiles.length === 0 || !events.summarize_selected) return;
    const count = selectedFiles.length;
    summarizeViewer.$title.textContent = `Summarize — ${count} item${count !== 1 ? 's' : ''}`;
    summarizeViewer.$textarea.value = `Building summarization prompt for ${count} item${count !== 1 ? 's' : ''}…`;
    summarizeViewer.modal.classList.add('is-active');
    document.documentElement.classList.add('is-clipped');
    socket.emit(events.summarize_selected, { file_paths: selectedFiles }, (resp) => {
      summarizeViewer.$textarea.value = (resp && resp.prompt) || 'No data returned.';
    });
  }

  const viewer = createViewer({
    schema,
    socket,
    rootEl,
    openActionById: (id) => {
      const entry = actionTriggerMap[id];
      if (entry) triggerAction(entry.action, entry.btn);
    },
  });

  // ── Search Bar Initialization ────────────────────────────────────────────
  let searchState = { text_query: '', mode: 'file-name', order: 'most-relevant', temperature: 0, seed: null };
  if (searchSpec.enabled !== false) {
    let modes = Array.isArray(searchSpec.modes) ? [...searchSpec.modes] : ['file-name'];
    const isRemoteOnly = path !== '' && path !== '/' && !path.startsWith('osfs://');
    if (searchSpec.disable_content_on_remote && isRemoteOnly) {
      modes = modes.filter((m) => m !== 'semantic-content');
    }
    const sbOpts = {
      container: searchMount,
      enableModes: modes,
      showOrder: searchSpec.show_order !== false,
      showTemperature: searchSpec.show_temperature !== false,
      temperatures: searchSpec.temperatures || [0, 0.2, 1, 2],
      keywords: searchSpec.keywords || [],
      autoSyncUrl: true,
      ensureDefaultsInUrl: true,
    };
    if (searchSpec.placeholder) sbOpts.placeholder = searchSpec.placeholder;
    const searchBar = new SearchBarComponent(sbOpts);
    searchState = searchBar.getState();
  }

  // ── Folder Tree ──────────────────────────────────────────────────────────
  const ftSpec = sidebarSpec.folder_tree || {};
  let folderListenersBound = false;

  loadFolderTree = () => {
    if (!ftSpec.enabled || !events.get_folders) return;
    socket.emit(events.get_folders, { path }, (response) => {
      if (!response || !response.folders) return;
      folderTreeMount.innerHTML = '';
      const allowMutations = Boolean(ftSpec.allow_mutations && hasCapability('write'));
      const fv = new FolderViewComponent(response.folders, response.folder_path || path, allowMutations);
      folderTreeMount.appendChild(fv.getDOMElement());

      if (!folderListenersBound) {
        folderListenersBound = true;
        if (ftSpec.toggle_root_on_active) {
          folderTreeMount.addEventListener('click', (e) => {
            const link = e.target.closest('a');
            if (!link) return;
            e.preventDefault();
            const href = link.getAttribute('href') || '';
            const clickedPath = new URLSearchParams(href.replace(/^\?/, '')).get('path') || '';
            const nextPath = (path === clickedPath) ? '' : clickedPath;
            navigateParams({ path: nextPath || null, page: 1 });
          });
        }
        const ctxActions = (ftSpec.context_actions || []).filter((a) => hasCapability(a.requires));
        if (ctxActions.length > 0) {
          folderTreeMount.addEventListener('contextmenu', (e) => {
            const link = e.target.closest('a');
            if (!link) return;
            e.preventDefault();
            const href = link.getAttribute('href') || '';
            const folderPath = new URLSearchParams(href.replace(/^\?/, '')).get('path') || '';
            ctxMenu.show(e.pageX, e.pageY, ctxActions.map((act) => ({
              label: act.label,
              action: () => {
                if (act.kind === 'recrawl_modal') {
                  openRecrawlModal(act, folderPath, { socket });
                }
              },
            })));
          });
        }
      }
    });
  };
  loadFolderTree();

  // ── Context Menu Builder (from schema.collection.context_menu) ───────────
  function showItemContextMenu(fileData, event) {
    const specItems = colSpec.context_menu || [];
    if (specItems.length === 0) return;

    const info = fileData.file_info || {};
    const mediaType = info.media_type || 'other';
    const menuItems = [];

    for (const item of specItems) {
      if (!hasCapability(item.requires)) continue;
      if (item.when === 'has_selection' && selectedFiles.length === 0) continue;
      if (Array.isArray(item.media_types) && !item.media_types.includes(mediaType)) continue;

      if (item.type === 'divider') {
        menuItems.push({ type: 'divider' });
        continue;
      }

      const icon = item.icon ? `fas fa-${item.icon}` : undefined;
      let label = item.label;
      if (item.id === 'edit_meta' && !hasCapability('edit_meta') && item.readonly_label) {
        label = item.readonly_label;
      }
      if (item.id === 'summarize_selected') {
        label = `Summarize ${selectedFiles.length} selected`;
      }

      menuItems.push({
        label,
        icon,
        action: () => {
          if (item.id === 'open_new_tab') openFileInNewTab(fileData);
          else if (item.id === 'download') downloadFile(fileData);
          else if (item.id === 'play') viewer.open(fileData);
          else if (item.id === 'find_similar') {
            navigateParams({
              text_query: fileData.full_path || fileData.file_path,
              mode: 'semantic-content',
              page: '1',
            });
          } else if (item.id === 'edit_meta') openMetaEditor(fileData);
          else if (item.id === 'show_description') openFullDescription(fileData);
          else if (item.id === 'move_single' && events.move_files) {
            selectedFiles = [fileData.full_path || fileData.file_path];
            updateSelectionBar();
            openMoveFilesModal({ socket, moveEvent: events.move_files, files: selectedFiles });
          } else if (item.id === 'summarize_selected') {
            runSummarizeSelected();
          }
        },
      });
    }

    if (menuItems.length > 0) {
      ctxMenu.show(event.pageX, event.pageY, menuItems);
    }
  }

  // ── Schema-Driven Preview Builder ────────────────────────────────────────
  const previewSpec = colSpec.preview || { kind: 'auto' };

  function renderPreview(fileData) {
    const info = fileData.file_info || {};
    const kind = previewSpec.kind || 'auto';

    if (kind === 'image') {
      const wrap = document.createElement('div');
      wrap.className = 'pswp-gallery__item is-flex-direction-column';
      wrap.style.cssText = 'width:100%; height:100%; aspect-ratio:1; display:flex; justify-content:center; align-items:center;';

      const starRating = new StarRatingComponent({
        callback: (rating) => {
          socket.emit(events.rate || 'emit_set_file_rating', {
            file_path: fileData.file_path,
            rating,
          });
          info.user_rating = rating;
        },
        initialRating: info.user_rating,
      });

      const imgUrl = buildServeUrl(fileData.file_path, false);
      const loader = document.createElement('img');
      loader.src = imgUrl;
      loader.onload = () => {
        const link = document.createElement('a');
        link.style.cssText = 'display:flex; justify-content:center; align-items:center; width:100%; height:100%; aspect-ratio:1;';
        link.href = imgUrl;
        link.target = '_blank';
        link.setAttribute('data-pswp-width', String(loader.width));
        link.setAttribute('data-pswp-height', String(loader.height));

        const reduced = resizeCanvasImage(loader, 400, 400);
        reduced.style.cssText = 'max-width:100%; max-height:100%; object-fit:contain;';
        link.append(reduced);
        wrap.prepend(link);

        const caption = document.createElement('div');
        caption.className = 'hidden-caption-content';
        caption.append(starRating.issueNewHtmlComponent({ containerType: 'div', isActive: true }));
        wrap.append(caption);
        loader.remove();
      };
      return wrap;
    }

    if (kind === 'video') {
      const box = document.createElement('div');
      box.className = 'video-preview-container';
      box.style.cssText = 'width:100%; aspect-ratio:16/9; display:flex; justify-content:center; align-items:center; overflow:hidden;';
      const fallback = () => {
        box.innerHTML = '';
        box.classList.add('has-background-light');
        const i = document.createElement('i');
        i.className = 'fas fa-film fa-3x has-text-grey';
        box.appendChild(i);
      };
      if (info.preview_path) {
        const img = document.createElement('img');
        img.src = buildServeUrl(info.preview_path, false);
        img.loading = 'lazy';
        img.style.cssText = 'max-width:100%; max-height:100%; object-fit:contain;';
        img.onerror = fallback;
        box.appendChild(img);
      } else {
        fallback();
      }
      return box;
    }

    if (kind === 'audio') {
      const box = document.createElement('div');
      box.style.cssText = 'width:100%; height:100%; display:flex; justify-content:center; align-items:center;';
      const cover = info.audiofile_data && info.audiofile_data.image;
      if (cover) {
        const img = document.createElement('img');
        img.src = cover;
        img.alt = fileData.base_name || '';
        img.style.cssText = 'max-width:100%; max-height:100%; object-fit:contain;';
        box.appendChild(img);
      } else {
        box.innerHTML = '<span class="icon is-large"><i class="fas fa-5x fa-music"></i></span>';
      }
      return box;
    }

    if (kind === 'text') {
      const p = document.createElement('p');
      p.className = 'files-text-snippet';
      p.textContent = info.preview_text || 'No preview available';
      return p;
    }

    if (kind === 'youtube') {
      const card = document.createElement('div');
      card.className = 'yt-card';
      const img = document.createElement('img');
      img.className = 'yt-card-thumb';
      img.src = info.preview_path
        ? (previewSpec.thumb_prefix || '/youtube_files/') + info.preview_path
        : '/static/icons/icon-192.png';
      img.alt = info.title || '';
      img.loading = 'lazy';
      card.appendChild(img);
      if (previewSpec.badge_field && info[previewSpec.badge_field]) {
        const badge = document.createElement('span');
        badge.className = 'yt-card-duration';
        badge.textContent = info[previewSpec.badge_field];
        card.appendChild(badge);
      }
      return card;
    }

    // Default: 'auto' (used by unified Files module)
    const mediaType = info.media_type || 'other';
    const ext = info.extension || '';

    if (mediaType === 'images') {
      const img = document.createElement('img');
      img.src = buildServeUrl(fileData.file_path, false);
      img.alt = fileData.base_name || '';
      img.loading = 'lazy';
      img.style.cssText = 'max-width:100%; max-height:100%; object-fit:contain;';
      return img;
    }

    if (mediaType === 'videos' && info.preview_path) {
      const wrap = document.createElement('div');
      wrap.style.cssText = 'position:relative; width:100%; height:100%; display:flex; align-items:center; justify-content:center;';
      const img = document.createElement('img');
      img.src = buildServeUrl(info.preview_path, false);
      img.alt = fileData.base_name || '';
      img.loading = 'lazy';
      img.style.cssText = 'max-width:100%; max-height:100%; object-fit:contain;';
      wrap.appendChild(img);
      const badge = document.createElement('span');
      badge.className = 'files-video-play-badge';
      badge.innerHTML = '<i class="fas fa-play"></i>';
      wrap.appendChild(badge);
      return wrap;
    }

    if (mediaType === 'text' && info.preview_text) {
      const div = document.createElement('div');
      div.className = 'files-text-snippet';
      div.textContent = info.preview_text;
      return div;
    }

    const box = document.createElement('div');
    box.className = 'files-type-icon-box';
    const icon = document.createElement('i');
    icon.className = pickAutoIconClass(mediaType, ext);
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

  // ── Schema-Driven Card Fields Builder (XSS-safe DOM creation) ────────────
  function renderCardFields(fileData) {
    const info = fileData.file_info || {};
    const wrap = document.createElement('div');
    wrap.className = 'p-2';
    wrap.style.wordBreak = 'break-word';

    for (const f of (colSpec.card_fields || [])) {
      const name = f.field;

      if (name === 'header_type_and_score') {
        const row = document.createElement('div');
        row.className = 'is-flex is-align-items-center is-justify-content-space-between mb-1';
        const tagMeta = typeTagMeta(info.media_type || 'other');
        const tag = document.createElement('span');
        tag.className = 'tag is-small ' + tagMeta.cls;
        tag.textContent = tagMeta.label;
        row.appendChild(tag);
        if (fileData.search_score !== null && fileData.search_score !== undefined) {
          const sc = document.createElement('span');
          sc.className = 'is-size-7 has-text-grey';
          sc.textContent = `Score: ${Number(fileData.search_score).toFixed(3)}`;
          row.appendChild(sc);
        }
        wrap.appendChild(row);
        continue;
      }

      if (name === 'search_score') {
        if (fileData.search_score !== null && fileData.search_score !== undefined) {
          const p = document.createElement('p');
          p.className = 'is-size-7';
          const b = document.createElement('b');
          b.textContent = `${f.label || 'Search Score'}: `;
          p.append(b, document.createTextNode(Number(fileData.search_score).toFixed(3)));
          wrap.appendChild(p);
        }
        continue;
      }

      if (name === 'title') {
        const p = document.createElement('p');
        p.className = 'schema-card-title is-size-6';
        const text = info.title || fileData.base_name || fileData.file_path || '';
        p.textContent = text;
        p.title = text;
        wrap.appendChild(p);
        continue;
      }

      if (name === 'folder_path') {
        const p = document.createElement('p');
        p.className = 'schema-card-path mb-2';
        p.textContent = formatDisplayFolder(fileData.file_path);
        p.title = fileData.file_path || '';
        wrap.appendChild(p);
        continue;
      }

      if (name === 'author') {
        if (info.author) {
          const p = document.createElement('p');
          p.className = 'schema-card-author mb-1';
          p.textContent = info.author;
          wrap.appendChild(p);
        }
        continue;
      }

      if (name === 'path') {
        const p = document.createElement('p');
        p.className = 'is-size-7';
        p.style.wordBreak = 'break-all';
        const b = document.createElement('b');
        b.textContent = `${f.label || 'Path'}: `;
        p.append(b, document.createTextNode(fileData.file_path || ''));
        wrap.appendChild(p);
        continue;
      }

      if (name === 'hash') {
        if (fileData.hash) {
          const p = document.createElement('p');
          p.className = 'is-size-7';
          p.style.wordBreak = 'break-all';
          const b = document.createElement('b');
          b.textContent = `${f.label || 'Hash'}: `;
          p.append(b, document.createTextNode(fileData.hash));
          wrap.appendChild(p);
        }
        continue;
      }

      if (name === 'user_rating') {
        const p = document.createElement('p');
        p.className = 'is-size-7 file-user-rating mt-1';
        const b = document.createElement('b');
        b.textContent = `${f.label || 'User rating'}: `;
        p.appendChild(b);

        if (f.format === 'stars') {
          const sr = new StarRatingComponent({ initialRating: info.user_rating });
          p.appendChild(sr.issueNewHtmlComponent({ containerType: 'span', isActive: Boolean(f.interactive) }));
        } else if (info.user_rating !== null && info.user_rating !== undefined) {
          const val = document.createElement('span');
          val.className = 'has-text-link has-text-weight-semibold';
          if (f.format === 'number_1') val.textContent = Number(info.user_rating).toFixed(1);
          else if (f.format === 'number') val.textContent = String(info.user_rating);
          else val.textContent = `${Number(info.user_rating).toFixed(2)}/10`;
          p.appendChild(val);
        } else {
          const na = document.createElement('span');
          na.className = 'has-text-grey';
          na.textContent = 'N/A';
          p.appendChild(na);
        }
        wrap.appendChild(p);
        continue;
      }

      if (name === 'model_rating') {
        const p = document.createElement('p');
        p.className = 'is-size-7 file-model-rating';
        const b = document.createElement('b');
        b.textContent = `${f.label || 'Model rating'}: `;
        p.appendChild(b);

        if (info.model_rating !== null && info.model_rating !== undefined) {
          const val = document.createElement('span');
          if (f.format === 'number_1') val.textContent = Number(info.model_rating).toFixed(1);
          else if (f.format === 'number') val.textContent = String(Math.round(Number(info.model_rating) * 100) / 100);
          else val.textContent = `${Number(info.model_rating).toFixed(2)}/10`;
          if (info.rating_is_stale) val.style.opacity = '0.6';
          p.appendChild(val);
          if (info.rating_is_stale) {
            const ic = document.createElement('i');
            ic.className = 'fa-regular fa-circle-question ml-1';
            ic.style.opacity = '0.6';
            ic.title = 'Rated by a previous model version, pending background update';
            p.appendChild(ic);
          }
        } else {
          p.appendChild(document.createTextNode('N/A '));
          const ic = document.createElement('i');
          ic.className = 'fa-regular fa-circle-question';
          ic.style.opacity = '0.5';
          ic.title = 'Waiting to be rated by the model';
          p.appendChild(ic);
        }
        wrap.appendChild(p);
        continue;
      }

      if (name === 'meta_summary') {
        const parts = (f.parts || []).map((k) => (k === 'file_size' ? fileData.file_size : info[k])).filter(Boolean);
        if (parts.length > 0) {
          const p = document.createElement('p');
          p.className = 'is-size-7 has-text-grey mt-1';
          p.textContent = parts.join(' · ');
          wrap.appendChild(p);
        }
        continue;
      }

      // Generic scalar info field (file_size, resolution, length, duration, publish_date, last_played, last_viewed)
      const rawVal = name === 'file_size' ? (fileData.file_size ?? info.file_size) : info[name];
      if (rawVal === null || rawVal === undefined || rawVal === '') continue;
      const p = document.createElement('p');
      p.className = 'is-size-7';
      if (f.label) {
        const b = document.createElement('b');
        b.textContent = `${f.label}: `;
        p.appendChild(b);
      }
      const displayVal = f.format === 'time_ago' ? timeAgo(rawVal) : String(rawVal);
      p.appendChild(document.createTextNode(displayVal));
      wrap.appendChild(p);
    }

    return wrap;
  }

  // ── Schema-Driven Card Actions Row (download button + selection checkbox) ─
  const cardActions = colSpec.card_actions || [];
  function renderCardActions(fileData) {
    if (cardActions.length === 0 && !selectionEnabled) return null;

    const row = document.createElement('div');
    row.className = 'is-flex is-align-items-center is-justify-content-space-between px-2 pb-2';
    row.addEventListener('click', (e) => e.stopPropagation());

    const left = document.createElement('div');
    for (const act of cardActions) {
      if (!hasCapability(act.requires)) continue;
      if (act.id === 'download') {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'button is-small is-light';
        btn.title = act.label || 'Download';
        btn.innerHTML = `<span class="icon is-small"><i class="fas fa-${act.icon || 'download'}"></i></span>`;
        btn.addEventListener('click', () => downloadFile(fileData));
        left.appendChild(btn);
      }
    }
    row.appendChild(left);

    if (selectionEnabled) {
      const lbl = document.createElement('label');
      lbl.className = 'b-checkbox checkbox is-medium mr-0';
      lbl.innerHTML = '<input type="checkbox" class="schema-select-cb"><span class="check is-success"></span>';
      const cb = lbl.querySelector('input');
      cb.dataset.filePath = fileData.full_path || fileData.file_path;
      cb.addEventListener('click', (event) => {
        event.stopPropagation();
        const checkboxes = Array.from(document.querySelectorAll('.schema-select-cb'));
        if (event.shiftKey && lastActivatedCheckbox) {
          const start = checkboxes.indexOf(cb);
          const end = checkboxes.indexOf(lastActivatedCheckbox);
          const [lo, hi] = [Math.min(start, end), Math.max(start, end)];
          for (let i = lo; i <= hi; i++) selectCheckbox(checkboxes[i], cb.checked);
        } else {
          selectCheckbox(cb, cb.checked);
        }
        lastActivatedCheckbox = cb.checked ? cb : null;
        updateSelectionBar();
      });
      row.appendChild(lbl);
    }

    return row;
  }

  // ── Article List Renderer (WebSearch & reading modules) ──────────────────
  function renderArticleList(filesData) {
    gridMount.innerHTML = '';
    if (!filesData || filesData.length === 0) {
      const empty = document.createElement('p');
      empty.textContent = 'No items to display.';
      gridMount.appendChild(empty);
      return;
    }

    for (const fileData of filesData) {
      const info = fileData.file_info || {};
      const card = document.createElement('div');
      card.className = 'ws-card';
      card.dataset.filePath = fileData.file_path;

      const body = document.createElement('div');
      body.className = 'ws-card-body';

      const titleEl = document.createElement('div');
      titleEl.className = 'ws-card-title';
      const titleLink = document.createElement('a');
      titleLink.href = '#';
      titleLink.textContent = info.title || fileData.base_name || fileData.file_path;
      titleLink.addEventListener('click', (e) => {
        e.preventDefault();
        viewer.open(fileData);
      });
      titleEl.appendChild(titleLink);
      body.appendChild(titleEl);

      if (info.url && /^https?:\/\//i.test(String(info.url).trim())) {
        const urlEl = document.createElement('div');
        urlEl.className = 'ws-card-url';
        const urlLink = document.createElement('a');
        urlLink.href = info.url;
        urlLink.target = '_blank';
        urlLink.rel = 'noopener noreferrer';
        urlLink.textContent = info.url;
        urlLink.addEventListener('click', () => {
          if (events.mark_viewed && fileData.hash) {
            socket.emit(events.mark_viewed, { hash: fileData.hash });
          }
        });
        urlEl.appendChild(urlLink);
        body.appendChild(urlEl);
      }

      if (info.preview_text) {
        const prev = document.createElement('div');
        prev.className = 'ws-card-preview';
        prev.textContent = info.preview_text;
        body.appendChild(prev);
      }
      card.appendChild(body);

      const ratingWrap = document.createElement('div');
      ratingWrap.className = 'ws-card-rating';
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
      ratingWrap.appendChild(star.issueNewHtmlComponent({ containerType: 'span', size: 22, isActive: true }));
      card.appendChild(ratingWrap);

      gridMount.appendChild(card);
    }
  }

  // ── Fetch & Render Collection ────────────────────────────────────────────
  function loadFiles() {
    if (!events.get_files) return;
    const payload = {
      path,
      page,
      pagination: (page - 1) * pageLimit,
      limit: pageLimit,
      text_query: searchState.text_query,
      seed: searchState.seed,
      mode: searchState.mode,
      order: searchState.order,
      temperature: searchState.temperature,
    };
    for (const flt of (searchSpec.filters || [])) {
      payload[flt.payload_key || flt.id] = activeFilters[flt.id];
    }

    socket.emit(events.get_files, payload, (response) => {
      if (!response) return;
      const filesData = response.files_data || [];
      viewer.onFilesLoaded(response);

      if (colSpec.layout === 'article_list') {
        renderArticleList(filesData);
        const total = response.total_files || 0;
        document.querySelectorAll('.schema-search-status').forEach((el) => {
          el.textContent = `${total} item${total !== 1 ? 's' : ''}`;
        });
      } else {
        const grid = new FileGridComponent({
          containerId: `#${gridContainerId}`,
          filesData,
          renderPreviewContent: renderPreview,
          renderCustomData: renderCardFields,
          renderActions: (cardActions.length > 0 || selectionEnabled) ? renderCardActions : null,
          handleFileClick: (fileData) => viewer.open(fileData),
          minTileWidth: colSpec.min_tile_width || '18rem',
          onContextMenu: (colSpec.context_menu && colSpec.context_menu.length > 0) ? showItemContextMenu : null,
          onMetaOpen: (colSpec.context_menu || []).some((i) => i.id === 'edit_meta') ? openMetaEditor : null,
        });
        // Re-notify viewer whenever user toggles Grid/List view
        const origRender = grid.render.bind(grid);
        grid.render = () => {
          origRender();
          viewer.onGridRendered();
        };
      }
      viewer.onGridRendered();

      // Top & bottom pagination
      const totalPages = Math.ceil((response.total_files || 0) / pageLimit);
      ['#schema-pagination-top', '#schema-pagination-bottom'].forEach((sel) => {
        const nav = document.querySelector(sel);
        if (!nav) return;
        const ul = nav.querySelector('.pagination-list');
        if (ul) ul.innerHTML = '';
        if (totalPages > 1) {
          const pattern = '?' + new URLSearchParams(window.location.search).toString();
          new PaginationComponent({
            containerId: sel,
            currentPage: page,
            totalPages,
            urlPattern: pattern,
          });
        }
      });
    });
  }
  loadFiles();

  // ── Live status, move/error alerts, and module reload/refresh events ─────
  if (events.status) {
    socket.on(events.status, (status) => {
      document.querySelectorAll('.schema-search-status').forEach((el) => {
        el.textContent = status;
      });
    });
  }

  if (events.move_complete) {
    socket.on(events.move_complete, (data) => {
      if (data && data.errors && data.errors.length > 0) {
        alert(`${data.message}\n\n${data.errors.join('\n')}`);
      }
      window.location.reload();
    });
  }

  if (events.show_error) {
    socket.on(events.show_error, (data) => {
      if (data && data.message) alert('Error: ' + data.message);
    });
  }

  for (const evName of (events.reload_events || [])) {
    socket.on(evName, (data) => {
      if (data && data.error) {
        console.error(`[${schema.name}] ${evName} error:`, data.error);
        return;
      }
      window.location.reload();
    });
  }

  for (const evName of (events.refresh_events || [])) {
    socket.on(evName, () => {
      loadFolderTree();
      loadFiles();
    });
  }
}
