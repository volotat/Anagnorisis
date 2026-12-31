/**
 * app.js — Main controller for Anagnorisis TV (served at /tv and packaged in clients/tizen/).
 *
 * Provides full consumption feature parity across every allowed module:
 *   - Server setup (LAN hostname or IP) + 6-digit device pairing
 *   - YouTube-TV Home recommendation shelves
 *   - Dynamic browsing of ALL modules (YouTube, Videos, Music, Images, Files, Text, WebSearch, ...)
 *   - Folder tree navigation, all 3 search modes, order, temperature, special keywords, Find Similar
 *   - Full-screen consumption players with remote 0-10 ratings and playback tracking
 */
import { AnagnorisisApi, DEFAULT_SERVER_URL, isPackagedTvApp } from './api.js';
import { iconSvg } from './icons.js';
import { SpatialNavigator } from './spatial_nav.js';
import { TvPlayer } from './player.js';

const TEMPERATURES = [0, 0.2, 1, 2];
const SEARCH_MODE_LABELS = {
  'file-name': 'Name',
  'semantic-content': 'Content',
  'semantic-metadata': 'Metadata',
};

function escapeHtml(str) {
  return String(str || '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function prettyKeyword(kw) {
  return kw.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

class AnagnorisisTvApp {
  constructor() {
    this.api = new AnagnorisisApi();
    this.modules = [];
    this.activeRoute = 'home'; // 'home' | 'search' | 'settings' | 'module:<name>'
    this.routeHistory = [];
    this.moduleStates = {}; // per-module filters, folder path, page, search state
    this.pairPollTimer = null;
    this.activeDeviceCode = null;
    this.toastTimer = null;

    // DOM handles
    this.setupScreen = document.getElementById('setup-screen');
    this.setupError = document.getElementById('setup-error');
    this.setupInfo = document.getElementById('setup-info');
    this.stepServer = document.getElementById('setup-step-server');
    this.stepAuth = document.getElementById('setup-step-auth');
    this.inputServerUrl = document.getElementById('input-server-url');
    this.appShell = document.getElementById('app-shell');
    this.navItemsEl = document.getElementById('nav-items');
    this.viewContainer = document.getElementById('view-container');
    this.mainStage = document.getElementById('main-stage');
    this.folderOverlay = document.getElementById('folder-overlay');
    this.folderTreeList = document.getElementById('folder-tree-list');
    this.toastEl = document.getElementById('tv-toast');

    this.nav = new SpatialNavigator({
      onKeyDown: (e, code, isTextInput) => {
        if (this.player.handleKeyDown(e, code, isTextInput)) return true;
        return false;
      },
      onBack: () => this.handleBack(),
      onMediaKey: (action) => this.player.handleMediaKey(action),
      onColorKey: (color) => this.handleColorKey(color),
    });

    this.player = new TvPlayer({
      api: this.api,
      nav: this.nav,
      onToast: (msg) => this.showToast(msg),
      onRated: () => {},
      onFindSimilar: (item) => this.openFindSimilar(item),
    });

    this._bindSetupEvents();
    this._bindFolderEvents();
  }

  async boot() {
    this.inputServerUrl.value = this.api.serverUrl || DEFAULT_SERVER_URL;

    // On first run inside a packaged TV app with no server configured yet,
    // open the server setup screen immediately without waiting on a failed ping.
    if (!this.api.serverUrl) {
      this.showSetup({ step: 'server' });
      return;
    }

    // Try resuming an existing session (browser cookie at /tv OR saved TV Bearer token)
    try {
      const ping = await this.api.ping();
      if (!ping.has_users) {
        this.showSetup({
          step: 'server',
          info: `Server reached (${this.api.serverUrl}), but initial Admin setup has not been completed yet. Open ${this.api.serverUrl}/setup in a browser first.`,
        });
        return;
      }
      try {
        await this.api.me();
        await this.enterApp();
        return;
      } catch (_) {
        // Server is reachable, just needs login or TV device pairing
        this.showSetup({ step: 'auth' });
        return;
      }
    } catch (_) {
      this.showSetup({ step: 'server' });
    }
  }

  // =========================================================================
  // SETUP, SERVER CONNECTION & 6-DIGIT TV DEVICE PAIRING
  // =========================================================================

  _bindSetupEvents() {
    document.getElementById('btn-connect-server').addEventListener('click', () => this.connectServer());
    this.inputServerUrl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || (e.keyCode || e.which) === 13) {
        e.preventDefault();
        this.connectServer();
      }
    });

    document.getElementById('btn-change-server').addEventListener('click', () => {
      this._stopPairingPoll();
      this.showSetup({ step: 'server' });
    });

    document.getElementById('tab-pair-mode').addEventListener('click', () => this._setAuthTab('pair'));
    document.getElementById('tab-password-mode').addEventListener('click', () => this._setAuthTab('password'));
    document.getElementById('btn-new-pair-code').addEventListener('click', () => this.startPairingFlow());

    const submitLogin = () => this.submitPasswordLogin();
    document.getElementById('btn-login-submit').addEventListener('click', submitLogin);
    document.getElementById('input-password').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || (e.keyCode || e.which) === 13) {
        e.preventDefault();
        submitLogin();
      }
    });
  }

  showSetup({ step = 'server', error = '', info = '' } = {}) {
    this._stopPairingPoll();
    this.appShell.classList.add('is-hidden');
    this.setupScreen.classList.remove('is-hidden');
    this.nav.setScope(this.setupScreen);

    this._setSetupMessages(error, info);
    this.stepServer.classList.toggle('is-hidden', step !== 'server');
    this.stepAuth.classList.toggle('is-hidden', step !== 'auth');

    if (step === 'server') {
      this.inputServerUrl.value = this.api.serverUrl || DEFAULT_SERVER_URL;
      const focusTarget = this.inputServerUrl.value
        ? document.getElementById('btn-connect-server')
        : this.inputServerUrl;
      this.nav.focus(focusTarget, { scroll: false });
    } else {
      // On TV default to 6-digit pairing code; users can switch to password with 1 click
      this._setAuthTab('pair');
    }
  }

  _setSetupMessages(error = '', info = '') {
    this.setupError.textContent = error;
    this.setupError.classList.toggle('is-hidden', !error);
    this.setupInfo.textContent = info;
    this.setupInfo.classList.toggle('is-hidden', !info);
  }

  async connectServer() {
    const raw = this.inputServerUrl.value.trim() || DEFAULT_SERVER_URL;
    if (!raw) {
      this._setSetupMessages('Please enter your Anagnorisis server address (e.g. http://192.168.1.100:5001).');
      this.nav.focus(this.inputServerUrl, { scroll: false });
      return;
    }
    this._setSetupMessages('', `Connecting to ${raw}...`);
    try {
      const ping = await this.api.ping(raw);
      this.api.setServerUrl(raw);
      if (!ping.has_users) {
        this._setSetupMessages(
          '',
          `Connected to ${this.api.serverUrl}, but no Admin account exists yet. Complete setup at ${this.api.serverUrl}/setup first.`
        );
        return;
      }
      // Check if an existing cookie or token already authenticates against this server
      try {
        await this.api.me();
        await this.enterApp();
        return;
      } catch (_) {}
      this.showSetup({ step: 'auth', info: `Connected to ${this.api.serverUrl}` });
    } catch (err) {
      this._setSetupMessages(`Could not reach ${raw}: ${err.message}`);
    }
  }

  _setAuthTab(mode) {
    const isPair = mode === 'pair';
    document.getElementById('tab-pair-mode').classList.toggle('is-active', isPair);
    document.getElementById('tab-password-mode').classList.toggle('is-active', !isPair);
    document.getElementById('panel-pair').classList.toggle('is-hidden', !isPair);
    document.getElementById('panel-password').classList.toggle('is-hidden', isPair);

    if (isPair) {
      this.startPairingFlow();
      this.nav.focus(document.getElementById('btn-new-pair-code'), { scroll: false });
    } else {
      this._stopPairingPoll();
      this.nav.focus(document.getElementById('input-username'), { scroll: false });
    }
  }

  async startPairingFlow() {
    this._stopPairingPoll();
    const codeEl = document.getElementById('pair-user-code');
    const urlEl = document.getElementById('pair-verify-url');
    const statusEl = document.getElementById('pair-status');
    codeEl.textContent = '...';
    urlEl.textContent = `${this.api.serverUrl}/account`;
    statusEl.textContent = 'Requesting pairing code...';

    const deviceName = isPackagedTvApp()
      ? (window.ANAG_TIZEN && window.ANAG_TIZEN.deviceName) || 'Samsung Smart TV'
      : 'Anagnorisis TV Browser';

    try {
      const data = await this.api.startDevicePairing(deviceName);
      this.activeDeviceCode = data.device_code;
      codeEl.textContent = data.user_code;
      statusEl.textContent = 'Waiting for approval on /account...';
      const intervalMs = Math.max(2000, (data.poll_interval || 3) * 1000);

      this.pairPollTimer = setInterval(async () => {
        if (!this.activeDeviceCode) return;
        try {
          const poll = await this.api.pollDevicePairing(this.activeDeviceCode);
          if (poll.status === 'approved') {
            this._stopPairingPoll();
            this.showToast(`Signed in as ${poll.user.display_name || poll.user.username}`);
            await this.enterApp();
          }
        } catch (err) {
          if (err.status === 410) {
            this._stopPairingPoll();
            statusEl.textContent = 'Code expired. Select "Generate New Code" to try again.';
          }
        }
      }, intervalMs);
    } catch (err) {
      statusEl.textContent = `Could not start pairing: ${err.message}`;
    }
  }

  _stopPairingPoll() {
    if (this.pairPollTimer) {
      clearInterval(this.pairPollTimer);
      this.pairPollTimer = null;
    }
    this.activeDeviceCode = null;
  }

  async submitPasswordLogin() {
    const username = document.getElementById('input-username').value.trim();
    const password = document.getElementById('input-password').value;
    if (!username || !password) {
      this._setSetupMessages('Please enter both username and password.');
      return;
    }
    this._setSetupMessages('', 'Signing in...');
    const deviceName = isPackagedTvApp() ? 'Samsung Smart TV' : 'Anagnorisis TV Browser';
    try {
      await this.api.login(username, password, deviceName);
      document.getElementById('input-password').value = '';
      await this.enterApp();
    } catch (err) {
      this._setSetupMessages(err.message || 'Sign-in failed.');
    }
  }

  // =========================================================================
  // MAIN SHELL & NAVIGATION RAIL
  // =========================================================================

  async enterApp() {
    this._stopPairingPoll();
    this.setupScreen.classList.add('is-hidden');
    this.appShell.classList.remove('is-hidden');
    this.nav.setScope(this.appShell);

    await this.refreshModules();
    this._renderNavRail();
    await this.navigate('home', { pushHistory: false });
  }

  async refreshModules() {
    const data = await this.api.getModules();
    this.modules = data.modules || [];
    for (const mod of this.modules) {
      if (!this.moduleStates[mod.name]) {
        this.moduleStates[mod.name] = {
          path: '',
          page: 1,
          limit: 24,
          text_query: mod.default_sort || '',
          mode: 'file-name',
          order: 'most-relevant',
          temperature: mod.default_sort === 'recommendation' ? 0.2 : 0,
          media_type: 'all',
          seed: Math.floor(Math.random() * 1e9),
        };
      }
    }
  }

  _renderNavRail() {
    this.navItemsEl.innerHTML = '';

    const addItem = (route, label, iconName) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nav-item' + (this.activeRoute === route ? ' is-active' : '');
      btn.dataset.route = route;
      btn.setAttribute('data-focusable', '');
      btn.innerHTML = `${iconSvg(iconName, 24)}<span class="nav-item-label">${escapeHtml(label)}</span>`;
      btn.addEventListener('click', () => this.navigate(route));
      this.navItemsEl.appendChild(btn);
    };

    addItem('home', 'Home', 'home');
    addItem('search', 'Search', 'search');

    const div1 = document.createElement('div');
    div1.className = 'nav-divider';
    this.navItemsEl.appendChild(div1);

    for (const mod of this.modules) {
      addItem(`module:${mod.name}`, mod.title || mod.name, mod.icon || 'cube');
    }

    const div2 = document.createElement('div');
    div2.className = 'nav-divider';
    this.navItemsEl.appendChild(div2);

    const userLabel = (this.api.user && (this.api.user.display_name || this.api.user.username)) || 'Settings';
    addItem('settings', userLabel, 'settings');
  }

  _highlightNavRoute(route) {
    this.navItemsEl.querySelectorAll('.nav-item').forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.route === route);
    });
  }

  async navigate(route, { pushHistory = true } = {}) {
    if (pushHistory && this.activeRoute && this.activeRoute !== route) {
      this.routeHistory.push(this.activeRoute);
      if (this.routeHistory.length > 20) this.routeHistory.shift();
    }
    this.activeRoute = route;
    this._highlightNavRoute(route);
    this.mainStage.scrollTop = 0;

    if (route === 'home') {
      await this.renderHomeView();
    } else if (route === 'search') {
      await this.renderSearchView();
    } else if (route === 'settings') {
      this.renderSettingsView();
    } else if (route.startsWith('module:')) {
      await this.renderModuleView(route.slice('module:'.length));
    }
  }

  // =========================================================================
  // HOME VIEW (YOUTUBE-TV HORIZONTAL RECOMMENDATION SHELVES)
  // =========================================================================

  async renderHomeView() {
    const displayName = (this.api.user && (this.api.user.display_name || this.api.user.username)) || '';
    this.viewContainer.innerHTML = `
      <div class="view-header">
        <div>
          <h1 class="view-title">Welcome${displayName ? ', ' + escapeHtml(displayName) : ''}</h1>
          <p class="view-subtitle">Personalized recommendations across your local &amp; shared libraries</p>
        </div>
        <button id="btn-home-refresh" class="tv-btn" type="button" data-focusable>Refresh Picks</button>
      </div>
      <div id="home-shelves-mount" class="empty-state"><h3>Loading your recommendations...</h3></div>
    `;
    document.getElementById('btn-home-refresh').addEventListener('click', () => this.renderHomeView());

    try {
      const data = await this.api.getHome(12);
      const mount = document.getElementById('home-shelves-mount');
      if (!mount) return;

      if (!data.shelves || data.shelves.length === 0) {
        mount.innerHTML = `
          <h3>${data.ready ? 'No media available yet' : 'Server is still initializing modules...'}</h3>
          <p>Use the left menu to browse modules, or ask an Admin to grant folder access.</p>
        `;
        this.nav.focusFirst(this.viewContainer);
        return;
      }

      mount.className = '';
      mount.innerHTML = '';

      for (const shelf of data.shelves) {
        const sec = document.createElement('section');
        sec.className = 'shelf';

        const header = document.createElement('div');
        header.className = 'shelf-header';
        header.innerHTML = `<h2 class="shelf-title">${escapeHtml(shelf.title)}</h2>`;

        const seeAll = document.createElement('button');
        seeAll.type = 'button';
        seeAll.className = 'tv-chip';
        seeAll.setAttribute('data-focusable', '');
        seeAll.textContent = `Open ${shelf.module} (${shelf.total_files})`;
        seeAll.addEventListener('click', () => {
          const st = this.moduleStates[shelf.module];
          if (st) {
            st.path = '';
            st.page = 1;
            st.text_query = shelf.query || '';
            st.mode = 'file-name';
            st.temperature = shelf.temperature || 0;
          }
          this.navigate(`module:${shelf.module}`);
        });
        header.appendChild(seeAll);
        sec.appendChild(header);

        const row = document.createElement('div');
        row.className = 'shelf-row';
        shelf.items.forEach((item, idx) => {
          row.appendChild(this._createMediaCard(item, shelf.items, idx));
        });
        sec.appendChild(row);
        mount.appendChild(sec);
      }

      const firstCard = mount.querySelector('.media-card');
      if (firstCard) this.nav.focus(firstCard, { scroll: false });
    } catch (err) {
      if (err.status === 401) {
        this.showSetup({ step: 'auth', error: 'Session expired. Please sign in again.' });
        return;
      }
      this.viewContainer.innerHTML = `<div class="empty-state"><h3>Could not load Home</h3><p>${escapeHtml(err.message)}</p></div>`;
    }
  }

  // =========================================================================
  // MODULE BROWSE VIEW (FULL FEATURE PARITY: FOLDERS, MODES, KEYWORDS, TEMP)
  // =========================================================================

  async renderModuleView(moduleName) {
    const mod = this.modules.find((m) => m.name === moduleName);
    if (!mod) {
      this.viewContainer.innerHTML = `<div class="empty-state"><h3>Module "${escapeHtml(moduleName)}" is not available.</h3></div>`;
      return;
    }

    const st = this.moduleStates[moduleName];
    const folderLabel = st.path ? st.path.replace(/^osfs:\/\//, '') : 'All Folders';

    const modesHtml = (mod.search_modes || ['file-name'])
      .map((m) => `<button type="button" class="tv-chip ${st.mode === m ? 'is-active' : ''}" data-focusable data-set-mode="${m}">${escapeHtml(SEARCH_MODE_LABELS[m] || m)}</button>`)
      .join('');

    const keywordsHtml = (mod.keywords || [])
      .map((kw) => `<button type="button" class="tv-chip ${st.text_query === kw ? 'is-active' : ''}" data-focusable data-set-kw="${kw}">${escapeHtml(prettyKeyword(kw))}</button>`)
      .join('');

    const tempsHtml = TEMPERATURES
      .map((t) => `<button type="button" class="tv-chip ${Number(st.temperature) === t ? 'is-active' : ''}" data-focusable data-set-temp="${t}">T=${t}</button>`)
      .join('');

    // Build declarative filter rows from the module's UI schema (falling back to legacy media_types)
    const schemaFilters = (mod.search && Array.isArray(mod.search.filters) && mod.search.filters.length > 0)
      ? mod.search.filters
      : (mod.media_types ? [{
          id: 'media_type',
          label: 'Type',
          options: mod.media_types.map((mt) => ({ value: mt, label: prettyKeyword(mt) })),
        }] : []);

    const mediaTypesHtml = schemaFilters
      .filter((f) => f.id === 'media_type' && Array.isArray(f.options))
      .map((f) => `<div class="toolbar-row">
           <span class="toolbar-label">${escapeHtml(f.label || 'Type')}</span>
           ${f.options.map((opt) => `<button type="button" class="tv-chip ${st.media_type === opt.value ? 'is-active' : ''}" data-focusable data-set-mtype="${escapeHtml(opt.value)}">${escapeHtml(opt.label || prettyKeyword(opt.value))}</button>`).join('')}
         </div>`)
      .join('');

    this.viewContainer.innerHTML = `
      <div class="view-header">
        <div>
          <h1 class="view-title">${escapeHtml(mod.title || mod.name)}</h1>
          <p class="view-subtitle">Folder: ${escapeHtml(folderLabel)}</p>
        </div>
        <div class="toolbar-row">
          <button id="btn-open-folders" class="tv-btn" type="button" data-focusable>Folders</button>
          ${st.path ? '<button id="btn-reset-folder" class="tv-btn" type="button" data-focusable>All Folders</button>' : ''}
        </div>
      </div>

      <div class="toolbar-stack">
        <div class="search-inline-row">
          <input id="mod-search-input" class="tv-input" type="text" data-focusable
                 data-submit-target="mod-search-go"
                 placeholder="Search ${escapeHtml(mod.title || mod.name)} or select a sort chip below..."
                 value="${escapeHtml(st.text_query || '')}">
          <button id="mod-search-go" class="tv-btn is-primary" type="button" data-focusable>Search</button>
          ${st.text_query ? '<button id="mod-search-clear" class="tv-btn" type="button" data-focusable>Clear</button>' : ''}
        </div>

        <div class="toolbar-row">
          <span class="toolbar-label">Mode</span>
          ${modesHtml}
          <span class="toolbar-label" style="margin-left:10px;">Order</span>
          <button id="mod-order-toggle" class="tv-chip" type="button" data-focusable>
            ${st.order === 'least-relevant' ? 'Least Relevant' : 'Most Relevant'}
          </button>
          <span class="toolbar-label" style="margin-left:10px;">Variety</span>
          ${tempsHtml}
        </div>

        ${keywordsHtml ? `<div class="toolbar-row"><span class="toolbar-label">Sort / Picks</span>${keywordsHtml}</div>` : ''}
        ${mediaTypesHtml}
      </div>

      <div id="mod-status-bar" class="status-bar"><span>Loading...</span><span></span></div>
      <div id="mod-grid-mount" class="media-grid"></div>
      <div id="mod-pagination" class="pagination-bar"></div>
    `;

    // Bind toolbar controls
    document.getElementById('btn-open-folders').addEventListener('click', () => this.openFolderPicker(moduleName));
    const resetFolderBtn = document.getElementById('btn-reset-folder');
    if (resetFolderBtn) {
      resetFolderBtn.addEventListener('click', () => {
        st.path = '';
        st.page = 1;
        this.renderModuleView(moduleName);
      });
    }

    const searchInput = document.getElementById('mod-search-input');
    const runSearch = () => {
      st.text_query = searchInput.value.trim();
      st.page = 1;
      st.seed = Math.floor(Math.random() * 1e9);
      this.renderModuleView(moduleName);
    };
    document.getElementById('mod-search-go').addEventListener('click', runSearch);
    searchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || (e.keyCode || e.which) === 13) {
        e.preventDefault();
        runSearch();
      }
    });
    const clearBtn = document.getElementById('mod-search-clear');
    if (clearBtn) {
      clearBtn.addEventListener('click', () => {
        st.text_query = '';
        st.page = 1;
        this.renderModuleView(moduleName);
      });
    }

    this.viewContainer.querySelectorAll('[data-set-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.mode = btn.dataset.setMode;
        st.page = 1;
        this.renderModuleView(moduleName);
      });
    });
    this.viewContainer.querySelectorAll('[data-set-kw]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.text_query = btn.dataset.setKw;
        st.page = 1;
        st.seed = Math.floor(Math.random() * 1e9);
        this.renderModuleView(moduleName);
      });
    });
    this.viewContainer.querySelectorAll('[data-set-temp]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.temperature = parseFloat(btn.dataset.setTemp);
        st.page = 1;
        st.seed = Math.floor(Math.random() * 1e9);
        this.renderModuleView(moduleName);
      });
    });
    this.viewContainer.querySelectorAll('[data-set-mtype]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.media_type = btn.dataset.setMtype;
        st.page = 1;
        this.renderModuleView(moduleName);
      });
    });
    document.getElementById('mod-order-toggle').addEventListener('click', () => {
      st.order = st.order === 'least-relevant' ? 'most-relevant' : 'least-relevant';
      st.page = 1;
      this.renderModuleView(moduleName);
    });

    await this._loadModuleItems(moduleName);
  }

  async _loadModuleItems(moduleName) {
    const st = this.moduleStates[moduleName];
    const gridMount = document.getElementById('mod-grid-mount');
    const statusBar = document.getElementById('mod-status-bar');
    const pagBar = document.getElementById('mod-pagination');
    if (!gridMount) return;

    try {
      const data = await this.api.getFiles(moduleName, {
        path: st.path,
        page: st.page,
        limit: st.limit,
        text_query: st.text_query,
        mode: st.mode,
        order: st.order,
        temperature: st.temperature,
        seed: st.seed,
        media_type: st.media_type,
      });

      const unindexedText = data.unindexed_count > 0 ? ` · ${data.unindexed_count} still indexing` : '';
      statusBar.innerHTML = `
        <span>Showing ${data.items.length} of ${data.total_files} items (Page ${data.page}/${data.total_pages})${unindexedText}</span>
        <span>${data.elapsed_ms} ms</span>
      `;

      gridMount.innerHTML = '';
      if (!data.items.length) {
        gridMount.className = 'empty-state';
        gridMount.innerHTML = '<h3>No items match this view</h3><p>Try clearing the search query or choosing another folder.</p>';
        pagBar.innerHTML = '';
        this.nav.focusFirst(this.viewContainer);
        return;
      }

      gridMount.className = 'media-grid';
      data.items.forEach((item, idx) => {
        gridMount.appendChild(this._createMediaCard(item, data.items, idx));
      });

      // Pagination controls
      pagBar.innerHTML = '';
      if (data.total_pages > 1) {
        const prevBtn = document.createElement('button');
        prevBtn.type = 'button';
        prevBtn.className = 'tv-btn';
        prevBtn.setAttribute('data-focusable', '');
        prevBtn.textContent = 'Previous Page';
        prevBtn.disabled = data.page <= 1;
        prevBtn.addEventListener('click', () => {
          st.page = Math.max(1, st.page - 1);
          this.renderModuleView(moduleName);
        });

        const pageInfo = document.createElement('span');
        pageInfo.className = 'settings-kv';
        pageInfo.textContent = `Page ${data.page} of ${data.total_pages}`;

        const nextBtn = document.createElement('button');
        nextBtn.type = 'button';
        nextBtn.className = 'tv-btn is-primary';
        nextBtn.setAttribute('data-focusable', '');
        nextBtn.textContent = 'Next Page';
        nextBtn.disabled = data.page >= data.total_pages;
        nextBtn.addEventListener('click', () => {
          st.page = Math.min(data.total_pages, st.page + 1);
          this.renderModuleView(moduleName);
        });

        pagBar.append(prevBtn, pageInfo, nextBtn);
      }

      const firstCard = gridMount.querySelector('.media-card');
      if (firstCard) this.nav.focus(firstCard, { scroll: false });
    } catch (err) {
      if (err.status === 401) {
        this.showSetup({ step: 'auth', error: 'Session expired. Please sign in again.' });
        return;
      }
      gridMount.className = 'empty-state';
      gridMount.innerHTML = `<h3>Could not load ${escapeHtml(moduleName)}</h3><p>${escapeHtml(err.message)}</p>`;
    }
  }

  // =========================================================================
  // GLOBAL SEARCH VIEW
  // =========================================================================

  async renderSearchView() {
    if (!this.searchState) {
      const defaultMod = (this.modules[0] && this.modules[0].name) || 'files';
      this.searchState = {
        module: defaultMod,
        query: '',
        mode: 'semantic-metadata',
        order: 'most-relevant',
        temperature: 0,
        page: 1,
      };
    }
    const ss = this.searchState;
    const activeMod = this.modules.find((m) => m.name === ss.module) || this.modules[0];
    if (activeMod && !activeMod.search_modes.includes(ss.mode)) {
      ss.mode = activeMod.search_modes[0] || 'file-name';
    }

    const modChips = this.modules
      .map((m) => `<button type="button" class="tv-chip ${ss.module === m.name ? 'is-active' : ''}" data-focusable data-s-mod="${m.name}">${escapeHtml(m.title || m.name)}</button>`)
      .join('');

    const modeChips = ((activeMod && activeMod.search_modes) || ['file-name'])
      .map((m) => `<button type="button" class="tv-chip ${ss.mode === m ? 'is-active' : ''}" data-focusable data-s-mode="${m}">${escapeHtml(SEARCH_MODE_LABELS[m] || m)}</button>`)
      .join('');

    const kwChips = ((activeMod && activeMod.keywords) || [])
      .map((kw) => `<button type="button" class="tv-chip ${ss.query === kw ? 'is-active' : ''}" data-focusable data-s-kw="${kw}">${escapeHtml(prettyKeyword(kw))}</button>`)
      .join('');

    this.viewContainer.innerHTML = `
      <div class="view-header">
        <div>
          <h1 class="view-title">Search</h1>
          <p class="view-subtitle">Filename, semantic content, and metadata search across every module</p>
        </div>
      </div>

      <div class="toolbar-stack">
        <div class="search-inline-row">
          <input id="global-search-input" class="tv-input" type="text" data-focusable
                 data-submit-target="global-search-go"
                 placeholder="Type a search phrase, description, or pick a keyword..."
                 value="${escapeHtml(ss.query)}">
          <button id="global-search-go" class="tv-btn is-primary" type="button" data-focusable>Search</button>
        </div>
        <div class="toolbar-row"><span class="toolbar-label">Module</span>${modChips}</div>
        <div class="toolbar-row">
          <span class="toolbar-label">Mode</span>${modeChips}
          <button id="global-search-order" class="tv-chip" type="button" data-focusable style="margin-left:10px;">
            ${ss.order === 'least-relevant' ? 'Least Relevant' : 'Most Relevant'}
          </button>
        </div>
        ${kwChips ? `<div class="toolbar-row"><span class="toolbar-label">Keywords</span>${kwChips}</div>` : ''}
      </div>

      <div id="search-status" class="status-bar"></div>
      <div id="search-results" class="media-grid"></div>
    `;

    const input = document.getElementById('global-search-input');
    const execute = async () => {
      ss.query = input.value.trim();
      ss.page = 1;
      await this._runGlobalSearch();
    };

    document.getElementById('global-search-go').addEventListener('click', execute);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || (e.keyCode || e.which) === 13) {
        e.preventDefault();
        execute();
      }
    });
    this.viewContainer.querySelectorAll('[data-s-mod]').forEach((btn) => {
      btn.addEventListener('click', () => {
        ss.module = btn.dataset.sMod;
        this.renderSearchView();
      });
    });
    this.viewContainer.querySelectorAll('[data-s-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        ss.mode = btn.dataset.sMode;
        this.renderSearchView();
      });
    });
    this.viewContainer.querySelectorAll('[data-s-kw]').forEach((btn) => {
      btn.addEventListener('click', () => {
        ss.query = btn.dataset.sKw;
        input.value = ss.query;
        execute();
      });
    });
    document.getElementById('global-search-order').addEventListener('click', () => {
      ss.order = ss.order === 'least-relevant' ? 'most-relevant' : 'least-relevant';
      this.renderSearchView();
    });

    if (ss.query) {
      await this._runGlobalSearch();
    } else {
      document.getElementById('search-results').className = 'empty-state';
      document.getElementById('search-results').innerHTML = '<h3>Search your library</h3><p>Enter a query above or click any keyword chip (like Recommendation or Rating).</p>';
      this.nav.focus(input, { scroll: false });
    }
  }

  async _runGlobalSearch() {
    const ss = this.searchState;
    const statusEl = document.getElementById('search-status');
    const mount = document.getElementById('search-results');
    statusEl.innerHTML = '<span>Searching...</span><span></span>';
    try {
      const data = await this.api.getFiles(ss.module, {
        path: '',
        page: ss.page,
        limit: 24,
        text_query: ss.query,
        mode: ss.mode,
        order: ss.order,
        temperature: ss.temperature,
      });
      statusEl.innerHTML = `<span>Found ${data.total_files} items in ${escapeHtml(ss.module)}</span><span>${data.elapsed_ms} ms</span>`;
      mount.innerHTML = '';
      if (!data.items.length) {
        mount.className = 'empty-state';
        mount.innerHTML = '<h3>No results found</h3><p>Try switching between Name, Content, and Metadata search modes.</p>';
        return;
      }
      mount.className = 'media-grid';
      data.items.forEach((item, idx) => {
        mount.appendChild(this._createMediaCard(item, data.items, idx));
      });
      const firstCard = mount.querySelector('.media-card');
      if (firstCard) this.nav.focus(firstCard, { scroll: false });
    } catch (err) {
      mount.className = 'empty-state';
      mount.innerHTML = `<h3>Search error</h3><p>${escapeHtml(err.message)}</p>`;
    }
  }

  openFindSimilar(item) {
    const targetMod = item.module || 'files';
    if (this.moduleStates[targetMod]) {
      const st = this.moduleStates[targetMod];
      st.path = '';
      st.page = 1;
      st.mode = 'semantic-content';
      st.text_query = item.file_path;
      st.order = 'most-relevant';
      st.temperature = 0;
      this.showToast(`Finding files similar to ${item.base_name}...`);
      this.navigate(`module:${targetMod}`);
    }
  }

  // =========================================================================
  // SETTINGS / ACCOUNT VIEW
  // =========================================================================

  renderSettingsView() {
    const u = this.api.user || {};
    const desktopLinkHtml = !isPackagedTvApp()
      ? '<button id="btn-open-desktop" class="tv-btn" type="button" data-focusable>Open Desktop Web UI</button>'
      : '';

    this.viewContainer.innerHTML = `
      <div class="view-header">
        <div>
          <h1 class="view-title">Account &amp; Connection</h1>
          <p class="view-subtitle">Connected Anagnorisis server and remote controls guide</p>
        </div>
      </div>

      <div class="settings-grid">
        <div class="settings-card">
          <h3>Connected Server</h3>
          <p class="settings-kv">Server: <strong>${escapeHtml(this.api.serverUrl)}</strong></p>
          <p class="settings-kv">Signed in as: <strong>${escapeHtml(u.display_name || u.username || 'Unknown')}</strong> (${escapeHtml(u.role || 'user')})</p>
          <p class="settings-kv">Auth method: <strong>${escapeHtml(this.api.authMethod)}</strong></p>
          <div class="toolbar-row" style="margin-top:8px;">
            ${desktopLinkHtml}
            <button id="btn-switch-server" class="tv-btn" type="button" data-focusable>Switch Server</button>
            <button id="btn-tv-signout" class="tv-btn is-danger" type="button" data-focusable>Sign Out</button>
          </div>
        </div>

        <div class="settings-card">
          <h3>Remote Control Shortcuts</h3>
          <p class="settings-kv"><strong>D-Pad Arrows:</strong> Navigate tiles, rails, and seek (-15s / +15s in video)</p>
          <p class="settings-kv"><strong>OK / Enter:</strong> Open item, Play/Pause video</p>
          <p class="settings-kv"><strong>Back / Esc:</strong> Close player, drawer, or go back</p>
          <p class="settings-kv"><strong>Red key:</strong> Jump directly to 0–10 Rating strip in player</p>
          <p class="settings-kv"><strong>Green key:</strong> Jump to Search · <strong>Blue key:</strong> Focus left menu</p>
        </div>
      </div>
    `;

    const desktopBtn = document.getElementById('btn-open-desktop');
    if (desktopBtn) {
      desktopBtn.addEventListener('click', () => { window.location.href = '/'; });
    }
    document.getElementById('btn-switch-server').addEventListener('click', () => {
      this.showSetup({ step: 'server' });
    });
    document.getElementById('btn-tv-signout').addEventListener('click', async () => {
      this.player.stopBackgroundMusic();
      await this.api.logout();
      this.showSetup({ step: 'auth', info: 'Signed out.' });
    });

    this.nav.focusFirst(this.viewContainer);
  }

  // =========================================================================
  // FOLDER PICKER DRAWER
  // =========================================================================

  _bindFolderEvents() {
    document.getElementById('btn-close-folders').addEventListener('click', () => this.closeFolderPicker());
    this.folderOverlay.addEventListener('click', (e) => {
      if (e.target === this.folderOverlay) this.closeFolderPicker();
    });
  }

  async openFolderPicker(moduleName) {
    this._folderPickerReturnEl = this.nav.focusedEl;
    document.getElementById('folder-overlay-title').textContent = `${moduleName} Folders`;
    this.folderTreeList.innerHTML = '<div class="empty-state"><h3>Loading folder tree...</h3></div>';
    this.folderOverlay.classList.remove('is-hidden');
    this.nav.pushScope(this.folderOverlay);

    try {
      const st = this.moduleStates[moduleName];
      const data = await this.api.getFolders(moduleName, st.path || '');
      const flattened = [];
      this._flattenFolders(data.folders, 0, flattened);

      this.folderTreeList.innerHTML = '';
      if (!flattened.length) {
        this.folderTreeList.innerHTML = '<div class="empty-state"><h3>No folders available</h3></div>';
        this.nav.focus(document.getElementById('btn-close-folders'), { scroll: false });
        return;
      }

      for (const node of flattened) {
        const btn = document.createElement('button');
        btn.type = 'button';
        const isCurrent = (st.path || '') === node.full_path || (!st.path && (node.full_path === '/' || node.full_path === ''));
        btn.className = 'folder-row-btn' + (isCurrent ? ' is-active' : '');
        btn.style.paddingLeft = `${16 + node.depth * 22}px`;
        btn.setAttribute('data-focusable', '');

        const dotHtml = node.type === 'server'
          ? `<span class="server-dot ${node.is_available === true ? 'is-online' : node.is_available === false ? 'is-offline' : ''}"></span>`
          : '';
        const countStr = node.total_files != null ? `[${node.total_files}]` : '';
        btn.innerHTML = `
          <span class="folder-row-left">${dotHtml}<span class="folder-row-name">${escapeHtml(node.name)}</span></span>
          <span class="folder-count">${escapeHtml(countStr)}</span>
        `;
        btn.addEventListener('click', () => {
          st.path = node.full_path === '/' ? '' : node.full_path;
          st.page = 1;
          this.closeFolderPicker();
          this.renderModuleView(moduleName);
        });
        this.folderTreeList.appendChild(btn);
      }
      this.nav.focusFirst(this.folderTreeList);
    } catch (err) {
      this.folderTreeList.innerHTML = `<div class="empty-state"><h3>Failed to load folders</h3><p>${escapeHtml(err.message)}</p></div>`;
    }
  }

  _flattenFolders(node, depth, out) {
    if (!node || typeof node !== 'object') return;
    const name = node.display_name || node.name || 'All Files';
    const fullPath = node.full_path !== undefined ? node.full_path : '';
    out.push({
      name,
      full_path: fullPath,
      depth,
      type: node.type || 'folder',
      is_available: node.is_available,
      total_files: node.total_files,
    });
    const subs = node.subfolders;
    if (Array.isArray(subs)) {
      for (const child of subs) this._flattenFolders(child, depth + 1, out);
    } else if (subs && typeof subs === 'object') {
      for (const key of Object.keys(subs)) this._flattenFolders(subs[key], depth + 1, out);
    }
  }

  closeFolderPicker() {
    if (this.folderOverlay.classList.contains('is-hidden')) return;
    this.folderOverlay.classList.add('is-hidden');
    this.nav.popScope(this.folderOverlay);
    if (this._folderPickerReturnEl) {
      this.nav.focus(this._folderPickerReturnEl, { scroll: false });
    } else {
      this.nav.focusFirst(this.viewContainer);
    }
  }

  // =========================================================================
  // MEDIA CARD FACTORY
  // =========================================================================

  _createMediaCard(item, queue, index) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'media-card';
    card.setAttribute('data-focusable', '');

    const ratingBadge = item.user_rating != null
      ? `<span class="card-badge-tr">★ ${Number(item.user_rating).toFixed(1)}</span>`
      : (item.model_rating != null ? `<span class="card-badge-tr" style="opacity:0.75;">~${Number(item.model_rating).toFixed(1)}</span>` : '');

    const durBadge = item.duration
      ? `<span class="card-badge-br">${escapeHtml(item.duration)}</span>`
      : '';

    const typeBadge = `<span class="card-badge-tl">${escapeHtml(item.media_type)}</span>`;

    let thumbInner = '';
    if (item.thumb_url) {
      thumbInner = `<img class="card-thumb-img" src="${escapeHtml(this.api.mediaUrl(item.thumb_url))}" alt="" loading="lazy">`;
    } else if ((item.media_type === 'text' || item.media_type === 'web') && item.preview_text) {
      thumbInner = `<div class="card-text-excerpt">${escapeHtml(item.preview_text)}</div>`;
    } else {
      const iconName =
        item.media_type === 'audio' ? 'music' :
        item.media_type === 'video' || item.media_type === 'youtube' ? 'film' :
        item.media_type === 'image' ? 'image' :
        item.media_type === 'web' ? 'globe' :
        'file-lines';
      thumbInner = `<div class="card-thumb-placeholder">${iconSvg(iconName, 44)}</div>`;
    }

    card.innerHTML = `
      <div class="card-thumb-wrap ${item.media_type === 'image' ? 'is-square' : ''}">
        ${thumbInner}
        ${typeBadge}
        ${ratingBadge}
        ${durBadge}
      </div>
      <div class="card-body">
        <div class="card-title">${escapeHtml(item.title || item.base_name)}</div>
        <div class="card-meta">${escapeHtml(item.subtitle || item.module)}</div>
      </div>
    `;

    card.addEventListener('click', () => {
      this.player.open(queue, index);
    });
    return card;
  }

  // =========================================================================
  // GLOBAL REMOTE KEYS (BACK & COLOR KEYS) + TOAST
  // =========================================================================

  handleBack() {
    if (this.player.isOpen) {
      this.player.handleBackPress();
      return;
    }
    if (!this.folderOverlay.classList.contains('is-hidden')) {
      this.closeFolderPicker();
      return;
    }
    if (!this.setupScreen.classList.contains('is-hidden')) {
      if (!this.stepAuth.classList.contains('is-hidden')) {
        this.showSetup({ step: 'server' });
      }
      return;
    }

    // If inside main content, Back pops route history or moves focus to left nav rail
    if (this.routeHistory.length > 0) {
      const prev = this.routeHistory.pop();
      this.navigate(prev, { pushHistory: false });
      return;
    }

    const navRail = document.getElementById('nav-rail');
    if (navRail && !navRail.contains(this.nav.focusedEl)) {
      const activeNav = navRail.querySelector('.nav-item.is-active') || navRail.querySelector('[data-focusable]');
      if (activeNav) {
        this.nav.focus(activeNav, { scroll: false });
        return;
      }
    }

    // On Samsung Tizen TV, pressing Back from Home inside the nav rail exits the TV app
    if (window.ANAG_TIZEN && typeof window.ANAG_TIZEN.exitApp === 'function') {
      window.ANAG_TIZEN.exitApp();
    }
  }

  handleColorKey(color) {
    if (color === 'red' && this.player.isOpen) {
      this.player.focusRatingStrip();
    } else if (color === 'green' && !this.player.isOpen) {
      this.navigate('search');
    } else if (color === 'yellow' && this.player.isOpen) {
      this.player.step(1);
    } else if (color === 'blue' && !this.player.isOpen) {
      const firstNav = this.navItemsEl.querySelector('[data-focusable]');
      if (firstNav) this.nav.focus(firstNav, { scroll: false });
    }
  }

  showToast(message) {
    this.toastEl.textContent = message;
    this.toastEl.classList.remove('is-hidden');
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      this.toastEl.classList.add('is-hidden');
    }, 3000);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  const app = new AnagnorisisTvApp();
  window.ANAGNORISIS_TV = app;
  app.boot();
});
