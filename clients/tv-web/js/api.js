/**
 * api.js — Thin REST client for Anagnorisis /api/v1/.
 *
 * Works seamlessly in two environments:
 *   1. Samsung Tizen .wgt (file:// origin) or external client:
 *      Connects to a configured server URL (or build-time local-config.js default)
 *      using a revocable Bearer token stored in localStorage.
 *   2. Desktop / TV browser at http://<server>/tv:
 *      Defaults to window.location.origin and reuses an existing browser cookie
 *      session (sending X-CSRFToken on writes) OR falls back to Bearer login/pairing.
 */

const STORAGE_SERVER_KEY = 'anag_tv_server_url';
const STORAGE_TOKEN_KEY = 'anag_tv_bearer_token';
export const DEFAULT_SERVER_URL =
  (typeof window !== 'undefined' && window.ANAG_DEFAULT_SERVER_URL) || '';

export function isPackagedTvApp() {
  return (
    window.location.protocol === 'file:' ||
    typeof window.tizen !== 'undefined' ||
    Boolean(window.ANAG_TIZEN)
  );
}

export function normalizeServerUrl(raw) {
  let s = (raw || '').trim();
  if (!s) return '';
  if (!/^https?:\/\//i.test(s)) {
    s = 'http://' + s;
  }
  return s.replace(/\/+$/, '');
}

export class AnagnorisisApi {
  constructor() {
    this.serverUrl = this._resolveInitialServerUrl();
    this.token = localStorage.getItem(STORAGE_TOKEN_KEY) || '';
    this.csrfToken = '';
    this.authMethod = this.token ? 'bearer' : 'cookie';
    this.user = null;
  }

  _resolveInitialServerUrl() {
    const saved = normalizeServerUrl(localStorage.getItem(STORAGE_SERVER_KEY) || '');
    if (saved) return saved;
    const configuredDefault =
      (typeof window !== 'undefined' && normalizeServerUrl(window.ANAG_DEFAULT_SERVER_URL || '')) ||
      DEFAULT_SERVER_URL;
    if (isPackagedTvApp()) {
      return configuredDefault;
    }
    if (window.location.protocol === 'http:' || window.location.protocol === 'https:') {
      return window.location.origin;
    }
    return configuredDefault;
  }

  setServerUrl(rawUrl) {
    const clean = normalizeServerUrl(rawUrl);
    this.serverUrl = clean;
    if (clean) {
      localStorage.setItem(STORAGE_SERVER_KEY, clean);
    } else {
      localStorage.removeItem(STORAGE_SERVER_KEY);
    }
  }

  setToken(token) {
    this.token = token || '';
    if (this.token) {
      this.authMethod = 'bearer';
      localStorage.setItem(STORAGE_TOKEN_KEY, this.token);
    } else {
      this.authMethod = 'cookie';
      localStorage.removeItem(STORAGE_TOKEN_KEY);
    }
  }

  isSameOriginAsPage() {
    return (
      !isPackagedTvApp() &&
      this.serverUrl &&
      this.serverUrl === window.location.origin
    );
  }

  buildUrl(path) {
    if (!path) return '';
    if (/^https?:\/\//i.test(path)) return path;
    const base = this.serverUrl || '';
    return base + (path.startsWith('/') ? path : '/' + path);
  }

  /**
   * Build a media/thumbnail/stream URL suitable for <img>, <video>, <audio>,
   * and Tizen AVPlay (appends ?api_key=<token> when using Bearer auth).
   */
  mediaUrl(path) {
    if (!path) return '';
    const full = this.buildUrl(path);
    if (!this.token) return full;
    const sep = full.includes('?') ? '&' : '?';
    return `${full}${sep}api_key=${encodeURIComponent(this.token)}`;
  }

  async request(path, options = {}) {
    const method = (options.method || 'GET').toUpperCase();
    const headers = { ...(options.headers || {}) };
    const fetchOpts = { method, headers };

    // Send cookies ONLY on same-origin browser sessions when not using Bearer.
    if (this.token) {
      headers['Authorization'] = `Bearer ${this.token}`;
      fetchOpts.credentials = 'omit';
    } else if (this.isSameOriginAsPage()) {
      fetchOpts.credentials = 'same-origin';
      if (method !== 'GET' && method !== 'HEAD' && this.csrfToken) {
        headers['X-CSRFToken'] = this.csrfToken;
      }
    } else {
      fetchOpts.credentials = 'omit';
    }

    if (options.body !== undefined) {
      headers['Content-Type'] = 'application/json';
      fetchOpts.body = JSON.stringify(options.body);
    }

    const url = this.buildUrl(path);
    const resp = await fetch(url, fetchOpts);
    let data = null;
    try {
      data = await resp.json();
    } catch (_) {
      data = { ok: resp.ok, error: resp.statusText || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      const err = new Error((data && data.error) || `Request failed (${resp.status})`);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  // ---- Discovery & Auth ----

  ping(serverUrlOverride = null) {
    const prev = this.serverUrl;
    if (serverUrlOverride) this.serverUrl = normalizeServerUrl(serverUrlOverride);
    return this.request('/api/v1/ping').catch((err) => {
      if (serverUrlOverride) this.serverUrl = prev;
      throw err;
    });
  }

  async me() {
    const data = await this.request('/api/v1/auth/me');
    this.user = data.user || null;
    this.authMethod = data.auth_method || this.authMethod;
    if (data.csrf_token) this.csrfToken = data.csrf_token;
    return data;
  }

  async login(username, password, deviceName) {
    const data = await this.request('/api/v1/auth/login', {
      method: 'POST',
      body: { username, password, device_name: deviceName },
    });
    if (data.token) this.setToken(data.token);
    this.user = data.user || null;
    return data;
  }

  async logout() {
    try {
      await this.request('/api/v1/auth/logout', { method: 'POST' });
    } catch (_) {
      // Clear local credentials even if server is temporarily unreachable.
    }
    this.setToken('');
    this.user = null;
    this.csrfToken = '';
  }

  startDevicePairing(deviceName) {
    return this.request('/api/v1/auth/device/start', {
      method: 'POST',
      body: { device_name: deviceName },
    });
  }

  async pollDevicePairing(deviceCode) {
    const data = await this.request('/api/v1/auth/device/poll', {
      method: 'POST',
      body: { device_code: deviceCode },
    });
    if (data.status === 'approved' && data.token) {
      this.setToken(data.token);
      this.user = data.user || null;
    }
    return data;
  }

  // ---- Library & Modules ----

  getModules() {
    return this.request('/api/v1/modules');
  }

  getHome(limit = 12) {
    return this.request(`/api/v1/home?limit=${encodeURIComponent(limit)}`);
  }

  getFolders(moduleName, path = '') {
    const q = path ? `?path=${encodeURIComponent(path)}` : '';
    return this.request(`/api/v1/modules/${encodeURIComponent(moduleName)}/folders${q}`);
  }

  getFiles(moduleName, params = {}) {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') {
        qs.set(k, String(v));
      }
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return this.request(`/api/v1/modules/${encodeURIComponent(moduleName)}/files${suffix}`);
  }

  // ---- Media, Streaming, Ratings & Tracking ----

  startHls(filePath) {
    return this.request('/api/v1/media/hls/start', {
      method: 'POST',
      body: { file_path: filePath },
    });
  }

  stopHls(streamId) {
    return this.request('/api/v1/media/hls/stop', {
      method: 'POST',
      body: { stream_id: streamId },
    });
  }

  resolveYoutubeStream(youtubeId, quality = '1080') {
    return this.request('/api/v1/media/youtube/stream', {
      method: 'POST',
      body: { youtube_id: youtubeId, quality },
    });
  }

  getTextContent(moduleName, filePath) {
    const qs = new URLSearchParams({ module: moduleName, path: filePath });
    return this.request(`/api/v1/media/content?${qs.toString()}`);
  }

  rateItem({ module, file_path, rating, hash }) {
    return this.request('/api/v1/media/rate', {
      method: 'POST',
      body: { module, file_path, rating, hash },
    });
  }

  trackEvent(payload) {
    return this.request('/api/v1/media/track', {
      method: 'POST',
      body: payload,
    }).catch(() => {});
  }
}
