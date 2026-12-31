#!/usr/bin/env bash
# =============================================================================
# Anagnorisis — Samsung Tizen TV (.wgt) Builder, Signer & Deployer
#
# Builds a signed .wgt for your Samsung Smart TV (Tizen 5.5+) and installs it
# over LAN via Developer Mode. Supports either:
#   - apps2samsung-cli (auto-detected on PATH or via APPS2SAMSUNG_CLI env var)
#   - Tizen Studio CLI (`tizen` + `sdb`, auto-detected on PATH or ~/tizen-studio)
#
# Usage:
#   ./clients/tizen/build.sh --deploy <TV_LAN_IP>
#   ./clients/tizen/build.sh --sign-only <TV_LAN_IP>
#   ./clients/tizen/build.sh --profile MyTV --deploy <TV_LAN_IP>
#   ./clients/tizen/build.sh --deploy <TV_LAN_IP> --server http://anagnorisis.local:5001
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TV_WEB_DIR="${SCRIPT_DIR}/../tv-web"
DIST_DIR="${SCRIPT_DIR}/dist"
OUT_DIR="${SCRIPT_DIR}"

# Automatically pick up standard Linux install locations for Tizen Studio
for p in "$HOME/tizen-studio/tools/ide/bin" "$HOME/tizen-studio/tools"; do
  if [[ -d "$p" && ":$PATH:" != *":$p:"* ]]; then
    export PATH="$p:$PATH"
  fi
done

CERT_PROFILE=""
TV_IP=""
SIGN_ONLY=false
DEFAULT_SERVER_URL="${ANAGNORISIS_DEFAULT_SERVER_URL:-}"
APPS2SAMSUNG_BIN="${APPS2SAMSUNG_CLI:-}"
if [[ -z "${APPS2SAMSUNG_BIN}" ]] && command -v apps2samsung-cli >/dev/null 2>&1; then
  APPS2SAMSUNG_BIN="$(command -v apps2samsung-cli)"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)   CERT_PROFILE="$2"; shift 2 ;;
    --deploy)    TV_IP="$2"; shift 2 ;;
    --sign-only) TV_IP="$2"; SIGN_ONLY=true; shift 2 ;;
    --server)    DEFAULT_SERVER_URL="$2"; shift 2 ;;
    --out)       OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "${OUT_DIR}"

echo "==> Staging Samsung Tizen project into ${DIST_DIR}..."
rm -rf "${DIST_DIR}"
mkdir -p "${DIST_DIR}"

cp -R "${TV_WEB_DIR}/." "${DIST_DIR}/"
cp "${SCRIPT_DIR}/config.xml" "${DIST_DIR}/config.xml"
cp "${SCRIPT_DIR}/tizen-bridge.js" "${DIST_DIR}/tizen-bridge.js"
cp "${SCRIPT_DIR}/icon.png" "${DIST_DIR}/icon.png"
rm -f "${DIST_DIR}/README.md"

# Optional build-time default server URL injection (stays strictly in local dist/, never committed)
if [[ -n "${DEFAULT_SERVER_URL}" ]]; then
  printf 'window.ANAG_DEFAULT_SERVER_URL = %s;\n' "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "${DEFAULT_SERVER_URL}")" \
    > "${DIST_DIR}/local-config.js"
fi

# ── Backend 1: apps2samsung-cli (preferred when no Tizen Studio --profile is given)
if [[ -z "${CERT_PROFILE}" && -n "${APPS2SAMSUNG_BIN}" && -x "${APPS2SAMSUNG_BIN}" ]]; then
  if [[ -z "${TV_IP}" ]]; then
    echo "ERROR: Pass --deploy <TV_LAN_IP> or --sign-only <TV_LAN_IP> when using apps2samsung-cli." >&2
    exit 1
  fi
  RAW_WGT="${DIST_DIR}/AnagnorisisTV-raw.wgt"
  SIGNED_WGT="${OUT_DIR}/AnagnorisisTV-signed.wgt"
  rm -f "${RAW_WGT}" "${SIGNED_WGT}"
  (cd "${DIST_DIR}" && zip -qr "${RAW_WGT}" .)

  echo "==> Signing AnagnorisisTV.wgt for TV ${TV_IP} via apps2samsung-cli..."
  SIGN_EXTRA_ARGS=()
  CERT_INFO="$("${APPS2SAMSUNG_BIN}" --plain cert --tv "${TV_IP}" 2>/dev/null || true)"
  if grep -q "covered by: Partner" <<<"${CERT_INFO}" && ! grep -q "covered by: Public" <<<"${CERT_INFO}"; then
    SIGN_EXTRA_ARGS+=(--partner)
  fi

  "${APPS2SAMSUNG_BIN}" --plain sign "${RAW_WGT}" -o "${SIGNED_WGT}" --tv "${TV_IP}" "${SIGN_EXTRA_ARGS[@]}"
  echo "==> Signed widget ready: ${SIGNED_WGT}"

  if [[ "${SIGN_ONLY}" == "false" ]]; then
    echo "==> Installing Anagnorisis on Samsung TV ${TV_IP}..."
    "${APPS2SAMSUNG_BIN}" --plain -y install "${SIGNED_WGT}" --tv "${TV_IP}" "${SIGN_EXTRA_ARGS[@]}"
    echo "==> Done! Launch 'Anagnorisis' from your Samsung TV Apps panel."
  fi
  exit 0
fi

# ── Backend 2: Official Tizen Studio CLI (`tizen` + `sdb`)
if ! command -v tizen >/dev/null 2>&1; then
  echo ""
  echo "ERROR: Neither 'apps2samsung-cli' nor Tizen Studio 'tizen' CLI was found." >&2
  echo "Install apps2samsung-cli (or set APPS2SAMSUNG_CLI=/path/to/apps2samsung-cli) or Tizen Studio, then re-run:" >&2
  echo "  ./clients/tizen/build.sh --deploy <TV_LAN_IP>" >&2
  exit 1
fi

echo "==> Packaging and signing Anagnorisis .wgt via Tizen CLI..."
PKG_ARGS=(package -t wgt -o "${OUT_DIR}")
if [[ -n "${CERT_PROFILE}" ]]; then
  PKG_ARGS+=(-s "${CERT_PROFILE}")
fi
(cd "${DIST_DIR}" && tizen "${PKG_ARGS[@]}" -- .)

WGT_PATH="$(ls -1t "${OUT_DIR}"/*.wgt 2>/dev/null | head -n 1 || true)"
if [[ -z "${WGT_PATH}" ]]; then
  echo "ERROR: Tizen package step did not produce a .wgt file." >&2
  exit 1
fi
echo "==> Built signed package: ${WGT_PATH}"

if [[ -n "${TV_IP}" && "${SIGN_ONLY}" == "false" ]]; then
  command -v sdb >/dev/null 2>&1 || { echo "ERROR: 'sdb' not found on PATH." >&2; exit 1; }
  echo "==> Connecting to Samsung TV at ${TV_IP}..."
  sdb connect "${TV_IP}"

  TARGET_NAME="$(sdb devices | awk -v ip="${TV_IP}" '$1 ~ ip {print $3; exit}')"
  echo "==> Installing $(basename "${WGT_PATH}") on ${TARGET_NAME:-${TV_IP}:26101}..."
  if [[ -n "${TARGET_NAME}" ]]; then
    tizen install -n "$(basename "${WGT_PATH}")" -t "${TARGET_NAME}" -- "${OUT_DIR}" \
      || sdb -s "${TV_IP}:26101" install "${WGT_PATH}"
  else
    sdb -s "${TV_IP}:26101" install "${WGT_PATH}"
  fi
  echo "==> Done! Launch 'Anagnorisis' from the Apps panel on your Samsung TV."
fi
