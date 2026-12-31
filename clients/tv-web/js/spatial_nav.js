/**
 * spatial_nav.js — D-Pad / TV Remote Spatial Navigation Engine.
 *
 * Handles arrow-key geometric focus movement across [data-focusable] elements,
 * Samsung Tizen remote keys (Back=10009, media transport, color keys), and
 * seamless mouse/pointer focus synchronization when running in a browser at /tv.
 */

export const REMOTE_KEYS = {
  LEFT: 37,
  UP: 38,
  RIGHT: 39,
  DOWN: 40,
  ENTER: 13,
  BACKSPACE: 8,
  ESCAPE: 27,
  TIZEN_BACK: 10009,
  TIZEN_IME_DONE: 65376,
  TIZEN_IME_CANCEL: 65385,
  WEBOS_BACK: 461,
  MEDIA_PLAY: 415,
  MEDIA_PAUSE: 19,
  MEDIA_PLAY_PAUSE: 10252,
  MEDIA_STOP: 413,
  MEDIA_REWIND: 412,
  MEDIA_FAST_FORWARD: 417,
  MEDIA_NEXT: 10233,
  MEDIA_PREV: 10232,
  COLOR_RED: 403,
  COLOR_GREEN: 404,
  COLOR_YELLOW: 405,
  COLOR_BLUE: 406,
};

function isVisible(el) {
  if (!el || el.disabled || el.classList.contains('is-hidden')) return false;
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}

export class SpatialNavigator {
  constructor(handlers = {}) {
    this.handlers = handlers;
    this.focusedEl = null;
    this.scopeStack = [];
    this._bindEvents();
  }

  setScope(rootEl) {
    this.scopeStack = rootEl ? [rootEl] : [];
  }

  pushScope(rootEl) {
    if (rootEl) this.scopeStack.push(rootEl);
  }

  popScope(rootEl = null) {
    if (rootEl) {
      const idx = this.scopeStack.lastIndexOf(rootEl);
      if (idx !== -1) this.scopeStack.splice(idx, 1);
    } else {
      this.scopeStack.pop();
    }
  }

  getActiveScope() {
    for (let i = this.scopeStack.length - 1; i >= 0; i--) {
      const el = this.scopeStack[i];
      if (el && !el.classList.contains('is-hidden')) return el;
    }
    return document.body;
  }

  getFocusables(scopeEl = null) {
    const root = scopeEl || this.getActiveScope();
    return Array.from(root.querySelectorAll('[data-focusable]')).filter(isVisible);
  }

  focus(el, { scroll = true } = {}) {
    if (!el || !isVisible(el)) return false;
    if (this.focusedEl && this.focusedEl !== el) {
      this.focusedEl.classList.remove('is-focused');
      // Explicitly blur text inputs so Samsung Tizen's IME releases focus cleanly
      if (this.focusedEl.tagName === 'INPUT' || this.focusedEl.tagName === 'TEXTAREA') {
        try { this.focusedEl.blur(); } catch (_) {}
      }
    }
    this.focusedEl = el;
    el.classList.add('is-focused');
    try {
      el.focus({ preventScroll: true });
    } catch (_) {
      el.focus();
    }
    if (scroll && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'smooth' });
    }

    // Expand left nav rail automatically while focused inside it
    const navRail = document.getElementById('nav-rail');
    if (navRail) {
      navRail.classList.toggle('is-expanded', navRail.contains(el));
    }
    return true;
  }

  focusFirst(scopeEl = null) {
    const list = this.getFocusables(scopeEl);
    if (list.length > 0) {
      return this.focus(list[0], { scroll: false });
    }
    return false;
  }

  move(direction) {
    const scope = this.getActiveScope();
    const candidates = this.getFocusables(scope);
    if (candidates.length === 0) return false;

    const current =
      this.focusedEl && scope.contains(this.focusedEl) && isVisible(this.focusedEl)
        ? this.focusedEl
        : null;
    if (!current) {
      return this.focus(candidates[0]);
    }

    const curRect = current.getBoundingClientRect();
    const cx = curRect.left + curRect.width / 2;
    const cy = curRect.top + curRect.height / 2;

    let best = null;
    let bestScore = Infinity;

    for (const el of candidates) {
      if (el === current) continue;
      const r = el.getBoundingClientRect();
      const tx = r.left + r.width / 2;
      const ty = r.top + r.height / 2;
      const dx = tx - cx;
      const dy = ty - cy;

      let primary = 0;
      let secondary = 0;

      if (direction === 'left') {
        if (dx >= -4) continue;
        primary = -dx;
        secondary = Math.abs(dy);
      } else if (direction === 'right') {
        if (dx <= 4) continue;
        primary = dx;
        secondary = Math.abs(dy);
      } else if (direction === 'up') {
        if (dy >= -4) continue;
        primary = -dy;
        secondary = Math.abs(dx);
      } else if (direction === 'down') {
        if (dy <= 4) continue;
        primary = dy;
        secondary = Math.abs(dx);
      }

      // Strongly prefer elements aligned along the travel axis (prevents jumping
      // sideways into another column when pressing Up/Down).
      const score = primary + secondary * 2.6;
      if (score < bestScore) {
        bestScore = score;
        best = el;
      }
    }

    if (best) {
      return this.focus(best);
    }
    return false;
  }

  _bindEvents() {
    document.addEventListener('keydown', (e) => {
      const key = e.key;
      const code = e.keyCode || e.which;
      const activeTag = (document.activeElement && document.activeElement.tagName) || '';
      const isTextInput = activeTag === 'INPUT' || activeTag === 'TEXTAREA';

      // Let custom global hook intercept player/reader keys first
      if (this.handlers.onKeyDown && this.handlers.onKeyDown(e, code, isTextInput) === true) {
        return;
      }

      // Back button (Tizen 10009, webOS 461, Escape, or Backspace outside text inputs).
      // If pressed while a text input is focused, exit the input onto the next button first
      // so the user is never trapped inside an input field on a TV remote.
      if (
        code === REMOTE_KEYS.TIZEN_BACK ||
        code === REMOTE_KEYS.WEBOS_BACK ||
        key === 'Escape' ||
        (key === 'Backspace' && !isTextInput)
      ) {
        e.preventDefault();
        if (isTextInput) {
          try { document.activeElement.blur(); } catch (_) {}
          this.move('right') || this.move('down') || this.move('up');
          return;
        }
        if (this.handlers.onBack) this.handlers.onBack();
        return;
      }

      // Media transport & Samsung color keys
      if (code === REMOTE_KEYS.MEDIA_PLAY_PAUSE || key === 'MediaPlayPause') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('play-pause');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_PLAY || key === 'MediaPlay') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('play');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_PAUSE || key === 'MediaPause') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('pause');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_STOP || key === 'MediaStop') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('stop');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_REWIND || key === 'MediaRewind') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('rewind');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_FAST_FORWARD || key === 'MediaFastForward') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('forward');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_NEXT || key === 'MediaTrackNext') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('next');
        return;
      }
      if (code === REMOTE_KEYS.MEDIA_PREV || key === 'MediaTrackPrevious') {
        e.preventDefault();
        if (this.handlers.onMediaKey) this.handlers.onMediaKey('prev');
        return;
      }
      if (code === REMOTE_KEYS.COLOR_RED) {
        e.preventDefault();
        if (this.handlers.onColorKey) this.handlers.onColorKey('red');
        return;
      }
      if (code === REMOTE_KEYS.COLOR_GREEN) {
        e.preventDefault();
        if (this.handlers.onColorKey) this.handlers.onColorKey('green');
        return;
      }
      if (code === REMOTE_KEYS.COLOR_YELLOW) {
        e.preventDefault();
        if (this.handlers.onColorKey) this.handlers.onColorKey('yellow');
        return;
      }
      if (code === REMOTE_KEYS.COLOR_BLUE) {
        e.preventDefault();
        if (this.handlers.onColorKey) this.handlers.onColorKey('blue');
        return;
      }

      // Inside text inputs: handle Samsung Tizen IME Done/Cancel keys and allow
      // D-pad arrows (Up/Down, plus Right at end of text and Left at start) to
      // move smoothly out to adjacent buttons like Connect or Search.
      if (isTextInput) {
        const inputEl = document.activeElement;
        const val = typeof inputEl.value === 'string' ? inputEl.value : '';
        let caretAtStart = true;
        let caretAtEnd = true;
        try {
          if (typeof inputEl.selectionStart === 'number' && typeof inputEl.selectionEnd === 'number') {
            caretAtStart = inputEl.selectionStart === 0 && inputEl.selectionEnd === 0;
            caretAtEnd = inputEl.selectionStart >= val.length && inputEl.selectionEnd >= val.length;
          }
        } catch (_) {
          // Some input types do not expose selectionStart; allow leaving via arrows.
        }

        // Samsung TV on-screen keyboard "Done" (65376) -> submit / focus primary button
        if (code === REMOTE_KEYS.TIZEN_IME_DONE) {
          e.preventDefault();
          try { inputEl.blur(); } catch (_) {}
          const targetId = inputEl.dataset && inputEl.dataset.submitTarget;
          const targetBtn = targetId ? document.getElementById(targetId) : null;
          if (targetBtn && isVisible(targetBtn)) {
            this.focus(targetBtn, { scroll: false });
            targetBtn.click();
          } else {
            this.move('right') || this.move('down');
          }
          return;
        }

        // Samsung TV on-screen keyboard "Cancel" (65385) -> leave input cleanly
        if (code === REMOTE_KEYS.TIZEN_IME_CANCEL) {
          e.preventDefault();
          try { inputEl.blur(); } catch (_) {}
          this.move('right') || this.move('down') || this.move('up');
          return;
        }

        if (key === 'ArrowUp' || code === REMOTE_KEYS.UP) {
          e.preventDefault();
          this.move('up') || this.move('left');
        } else if (key === 'ArrowDown' || code === REMOTE_KEYS.DOWN) {
          e.preventDefault();
          this.move('down') || this.move('right');
        } else if ((key === 'ArrowRight' || code === REMOTE_KEYS.RIGHT) && caretAtEnd) {
          e.preventDefault();
          this.move('right') || this.move('down');
        } else if ((key === 'ArrowLeft' || code === REMOTE_KEYS.LEFT) && caretAtStart) {
          e.preventDefault();
          this.move('left') || this.move('up');
        }
        return;
      }

      // Standard D-pad directional arrows
      if (key === 'ArrowLeft' || code === REMOTE_KEYS.LEFT) {
        e.preventDefault();
        this.move('left');
      } else if (key === 'ArrowRight' || code === REMOTE_KEYS.RIGHT) {
        e.preventDefault();
        this.move('right');
      } else if (key === 'ArrowUp' || code === REMOTE_KEYS.UP) {
        e.preventDefault();
        this.move('up');
      } else if (key === 'ArrowDown' || code === REMOTE_KEYS.DOWN) {
        e.preventDefault();
        this.move('down');
      } else if (key === 'Enter' || code === REMOTE_KEYS.ENTER) {
        if (this.focusedEl && isVisible(this.focusedEl)) {
          e.preventDefault();
          this.focusedEl.click();
        }
      }
    });

    // Keep pointer hover/click aligned with spatial focus when used in a browser
    document.addEventListener('mouseover', (e) => {
      const target = e.target && e.target.closest ? e.target.closest('[data-focusable]') : null;
      if (target && this.getActiveScope().contains(target)) {
        this.focus(target, { scroll: false });
      }
    });
  }
}
