/**
 * tizen-bridge.js — Samsung Smart TV (Tizen 5.5+) Hardware Bridge.
 *
 * Loaded automatically by clients/tv-web/index.html when running inside a
 * packaged Tizen .wgt app. Provides:
 *   1. Samsung remote media & color button registration (tizen.tvinputdevice)
 *   2. Friendly TV model identification for /account paired-device listing
 *   3. Clean app exit on Back from the Home nav rail
 *   4. Optional Samsung AVPlay hardware-accelerated video playback hook
 *      (falls back cleanly to HTML5 / HLS if AVPlay is unavailable or rejects a URL)
 */
(function () {
  var REMOTE_KEYS_TO_REGISTER = [
    'MediaPlay',
    'MediaPause',
    'MediaPlayPause',
    'MediaStop',
    'MediaRewind',
    'MediaFastForward',
    'MediaTrackPrevious',
    'MediaTrackNext',
    'ColorF0Red',
    'ColorF1Green',
    'ColorF2Yellow',
    'ColorF3Blue',
  ];

  // Register extended hardware remote keys so keydown events reach spatial_nav.js
  try {
    if (window.tizen && window.tizen.tvinputdevice) {
      for (var i = 0; i < REMOTE_KEYS_TO_REGISTER.length; i++) {
        try {
          window.tizen.tvinputdevice.registerKey(REMOTE_KEYS_TO_REGISTER[i]);
        } catch (_) {
          // Some older/newer remotes omit individual keys; ignore safely.
        }
      }
    }
  } catch (_) {}

  // Identify TV model for clearer labeling in /account ("Paired Device: ...")
  var detectedModel = 'Samsung Smart TV';
  try {
    if (window.webapis && window.webapis.productinfo && window.webapis.productinfo.getRealModel) {
      var model = window.webapis.productinfo.getRealModel();
      if (model) detectedModel = 'Samsung TV (' + model + ')';
    }
  } catch (_) {}

  var avPlayActive = false;
  var avPlayPaused = false;

  function stopAVPlay() {
    if (!avPlayActive) return;
    avPlayActive = false;
    avPlayPaused = false;
    try {
      if (window.webapis && window.webapis.avplay) {
        var state = window.webapis.avplay.getState();
        if (state !== 'NONE' && state !== 'IDLE') {
          window.webapis.avplay.stop();
        }
        window.webapis.avplay.close();
      }
    } catch (_) {}
  }

  function playAVPlay(streamUrl, callbacks) {
    return new Promise(function (resolve) {
      if (!window.webapis || !window.webapis.avplay) {
        resolve(false);
        return;
      }
      stopAVPlay();
      try {
        var avplay = window.webapis.avplay;
        avplay.open(streamUrl);
        avplay.setDisplayRect(0, 0, window.innerWidth || 1920, window.innerHeight || 1080);
        avplay.setDisplayMethod('PLAYER_DISPLAY_MODE_LETTER_BOX');
        avplay.setListener({
          oncurrentplaytime: function (ms) {
            if (callbacks && callbacks.onTimeUpdate) {
              var durMs = 0;
              try { durMs = avplay.getDuration() || 0; } catch (_) {}
              callbacks.onTimeUpdate(ms / 1000, durMs / 1000);
            }
          },
          onstreamcompleted: function () {
            stopAVPlay();
            if (callbacks && callbacks.onEnded) callbacks.onEnded();
          },
          onerror: function () {
            stopAVPlay();
          },
        });
        avplay.prepareAsync(
          function () {
            avPlayActive = true;
            avPlayPaused = false;
            avplay.play();
            resolve(true);
          },
          function () {
            stopAVPlay();
            resolve(false);
          }
        );
      } catch (_) {
        stopAVPlay();
        resolve(false);
      }
    });
  }

  function toggleAVPlay() {
    if (!avPlayActive || !window.webapis || !window.webapis.avplay) return false;
    try {
      if (avPlayPaused) {
        window.webapis.avplay.play();
        avPlayPaused = false;
      } else {
        window.webapis.avplay.pause();
        avPlayPaused = true;
      }
    } catch (_) {}
    return avPlayPaused;
  }

  function seekAVPlay(deltaSec) {
    if (!avPlayActive || !window.webapis || !window.webapis.avplay) return;
    try {
      if (deltaSec >= 0) {
        window.webapis.avplay.jumpForward(Math.round(deltaSec * 1000));
      } else {
        window.webapis.avplay.jumpBackward(Math.round(Math.abs(deltaSec) * 1000));
      }
    } catch (_) {}
  }

  function exitApp() {
    stopAVPlay();
    try {
      if (window.tizen && window.tizen.application) {
        window.tizen.application.getCurrentApplication().exit();
      }
    } catch (_) {}
  }

  // Release hardware decoder cleanly when TV sleeps or user switches apps
  document.addEventListener('visibilitychange', function () {
    if (document.hidden && avPlayActive) {
      stopAVPlay();
    }
  });

  window.ANAG_TIZEN = {
    deviceName: detectedModel,
    playAVPlay: playAVPlay,
    toggleAVPlay: toggleAVPlay,
    seekAVPlay: seekAVPlay,
    stopAVPlay: stopAVPlay,
    exitApp: exitApp,
  };
})();
