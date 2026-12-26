#!/usr/bin/env bash
# =============================================================================
# Anagnorisis — Host-Side Safe Updater (Manual or Scheduled via cron)
# =============================================================================
# Keeps a homelab instance seamlessly up to date WITHOUT mounting docker.sock
# inside the web container. Off by default: nothing runs automatically unless
# you run this script manually or install the cron schedule.
#
# What this script does:
#   1. Checks the main Anagnorisis git repository AND any external module git
#      repositories installed under modules/<ModuleName>/ for new commits.
#   2. Pulls updates safely with `git pull --ff-only` (refuses to clobber
#      uncommitted tracked edits; never touches gitignored config/models/logs
#      or local non-git modules).
#   3. Tags the current Docker image as `anagnorisis:rollback` and builds the
#      new image WHILE the running container keeps serving users (near-zero
#      downtime even if Python dependencies changed).
#   4. Queries the container's loopback-only `/internal/status` endpoint and
#      waits until important processes finish (model training, DB/memory
#      migrations, YouTube/WebSearch imports/crawls, active video streams, or
#      an active GPU indexing batch). If still busy when --wait-timeout is
#      reached, leaves the new image built and defers restart to the next run.
#   5. Creates a safe online SQLite backup of `project.db` before restarting
#      (keeps the last --keep-backups rolling backups).
#   6. Swaps the container (`docker compose up -d`) and verifies the new build
#      boots cleanly. If startup fails, automatically rolls back git commits
#      and restores `anagnorisis:rollback`.
#
# Usage:
#   ./scripts/auto_update.sh [OPTIONS]
#
# Options:
#   --branch NAME         Main repo branch to track (default: current branch)
#   --container NAME      Container name (default: auto-detected or anagnorisis-app)
#   --service NAME        Compose service name (default: anagnorisis)
#   --compose-file FILE   Compose file to pass via -f (repeatable; defaults to
#                         docker-compose.yaml + docker-compose.override.yaml)
#   --wait-timeout SEC    Max seconds to wait for busy tasks/streams before
#                         deferring restart to the next run (default: 1800)
#   --poll-interval SEC   Seconds between idle checks (default: 15)
#   --health-timeout SEC  Max seconds to wait for new container to become ready
#                         before rolling back (default: 180)
#   --keep-backups N      Number of pre-update project.db backups to keep (default: 3)
#   --no-modules          Skip checking external git repos under modules/*/
#   --force               Skip idle wait and rebuild/restart even if no new commits
#   --dry-run             Check for updates and report without changing anything
#   --install-cron [MIN]  Enable automatic updates in your user crontab (default: every 15 min)
#   --uninstall-cron      Remove automatic updates from your user crontab
#   -h, --help            Show this help message
# =============================================================================
set -euo pipefail

# Cron runs with a minimal PATH; ensure standard binary locations are included.
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BRANCH=""
CONTAINER_NAME=""
SERVICE_NAME="anagnorisis"
COMPOSE_FILES=()
WAIT_TIMEOUT=1800
POLL_INTERVAL=15
HEALTH_TIMEOUT=180
KEEP_BACKUPS=3
CHECK_MODULES=true
FORCE=false
DRY_RUN=false

log() {
    printf '[%s] [auto-update] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

warn() {
    printf '[%s] [auto-update] WARNING: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2
}

die() {
    printf '[%s] [auto-update] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2
    exit 1
}

print_help() {
    sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'
}

CRON_TAG="# anagnorisis-autoupdate:${REPO_ROOT}"

install_cron() {
    local interval="${1:-15}"
    if ! [[ "${interval}" =~ ^[0-9]+$ ]] || (( interval < 1 || interval > 59 )); then
        die "Cron interval must be a number of minutes between 1 and 59 (got '${interval}')."
    fi
    command -v crontab >/dev/null 2>&1 || die "'crontab' command not found on this machine."

    mkdir -p "${REPO_ROOT}/logs"
    local log_path="${REPO_ROOT}/logs/autoupdate.log"
    local cron_line="*/${interval} * * * * \"${REPO_ROOT}/scripts/auto_update.sh\" >> \"${log_path}\" 2>&1 ${CRON_TAG}"

    local existing
    existing="$(crontab -l 2>/dev/null || true)"
    {
        printf '%s\n' "${existing}" | grep -v -F "${CRON_TAG}" | sed '/^$/d' || true
        printf '%s\n' "${cron_line}"
    } | crontab -

    log "Automatic updates enabled (every ${interval} minutes via user crontab)."
    log "Logs will be written to: ${log_path}"
    log "To disable later, run: ./scripts/auto_update.sh --uninstall-cron"
}

uninstall_cron() {
    command -v crontab >/dev/null 2>&1 || die "'crontab' command not found on this machine."
    local existing filtered
    existing="$(crontab -l 2>/dev/null || true)"
    filtered="$(printf '%s\n' "${existing}" | grep -v -F "${CRON_TAG}" || true)"
    if [[ -z "${filtered}" ]]; then
        crontab -r 2>/dev/null || true
    else
        printf '%s\n' "${filtered}" | crontab -
    fi
    log "Automatic updates removed from your user crontab."
}

# ── Parse arguments ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --branch)         BRANCH="$2"; shift 2 ;;
        --container)      CONTAINER_NAME="$2"; shift 2 ;;
        --service)        SERVICE_NAME="$2"; shift 2 ;;
        --compose-file)   COMPOSE_FILES+=("-f" "$2"); shift 2 ;;
        --wait-timeout)   WAIT_TIMEOUT="$2"; shift 2 ;;
        --poll-interval)  POLL_INTERVAL="$2"; shift 2 ;;
        --health-timeout) HEALTH_TIMEOUT="$2"; shift 2 ;;
        --keep-backups)   KEEP_BACKUPS="$2"; shift 2 ;;
        --no-modules)     CHECK_MODULES=false; shift ;;
        --force)          FORCE=true; shift ;;
        --dry-run)        DRY_RUN=true; shift ;;
        --install-cron)
            if [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]]; then
                install_cron "$2"
            else
                install_cron 15
            fi
            exit 0
            ;;
        --uninstall-cron)
            uninstall_cron
            exit 0
            ;;
        -h|--help)        print_help; exit 0 ;;
        *) die "Unknown option: $1 (use --help for usage)" ;;
    esac
done

cd "${REPO_ROOT}"

# ── Single-instance lock (prevents overlapping timer runs) ───────────────────
LOCK_DIR="${REPO_ROOT}/logs"
mkdir -p "${LOCK_DIR}"
LOCK_FILE="${LOCK_DIR}/.anagnorisis_autoupdate.lock"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    log "Another auto_update.sh run is already in progress. Exiting."
    exit 0
fi

# ── Compose command & container/image auto-detection ─────────────────────────
COMPOSE_CMD=(docker compose)
if [[ ${#COMPOSE_FILES[@]} -gt 0 ]]; then
    COMPOSE_CMD+=("${COMPOSE_FILES[@]}")
fi

if [[ -z "${CONTAINER_NAME}" ]]; then
    CONTAINER_NAME="$("${COMPOSE_CMD[@]}" config 2>/dev/null \
        | awk '/container_name:/ {print $2; exit}' | tr -d '"' || true)"
    CONTAINER_NAME="${CONTAINER_NAME:-anagnorisis-app}"
fi

IMAGE_NAME="$("${COMPOSE_CMD[@]}" config 2>/dev/null \
    | awk '/image:/ {print $2; exit}' | tr -d '"' || true)"
IMAGE_NAME="${IMAGE_NAME:-anagnorisis:cuda}"
ROLLBACK_IMAGE="${IMAGE_NAME%%:*}:rollback"

# ── Helper: inspect running container state ──────────────────────────────────
container_is_running() {
    [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo false)" == "true" ]]
}

# True if a newer Docker image was already built on a previous run (e.g. when
# restart was deferred because a training job or movie stream was active).
has_pending_image_swap() {
    if ! container_is_running; then
        return 1
    fi
    local running_id built_id
    running_id="$(docker inspect -f '{{.Image}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
    built_id="$(docker image inspect -f '{{.Id}}' "${IMAGE_NAME}" 2>/dev/null || true)"
    [[ -n "${running_id}" && -n "${built_id}" && "${running_id}" != "${built_id}" ]]
}

# ── Helper: query loopback-only /internal/status inside the container ────────
query_internal_status() {
    docker exec "${CONTAINER_NAME}" curl -fsS --max-time 5 http://127.0.0.1:5001/internal/status 2>/dev/null
}

# ── Step 1: Discover updates in main repo + external module git repos ────────
if [[ -z "${BRANCH}" ]]; then
    BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || true)"
    [[ -n "${BRANCH}" ]] || die "Main repository is in detached HEAD state; pass --branch NAME."
fi

# Track every repo that will be updated so rollback can restore all of them.
# Parallel arrays: UPDATED_REPO_PATHS[i], UPDATED_REPO_OLD_SHAS[i], UPDATED_REPO_TARGETS[i]
UPDATED_REPO_PATHS=()
UPDATED_REPO_OLD_SHAS=()
UPDATED_REPO_TARGETS=()

check_repo_for_updates() {
    local repo_dir="$1"
    local label="$2"
    local explicit_branch="${3:-}"

    # Refuse to touch a repo with uncommitted changes to tracked files
    if [[ -n "$(git -C "${repo_dir}" status --porcelain --untracked-files=no)" ]]; then
        warn "${label} has uncommitted edits to tracked files; skipping."
        return 1
    fi

    local upstream_ref=""
    if [[ -n "${explicit_branch}" ]]; then
        if ! git -C "${repo_dir}" fetch --quiet origin "${explicit_branch}"; then
            warn "git fetch failed for ${label} (origin/${explicit_branch}); skipping."
            return 1
        fi
        upstream_ref="origin/${explicit_branch}"
    else
        # External module: use its configured upstream tracking branch
        upstream_ref="$(git -C "${repo_dir}" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)"
        if [[ -z "${upstream_ref}" ]]; then
            log "${label}: no upstream tracking branch configured; skipping."
            return 0
        fi
        local remote_name="${upstream_ref%%/*}"
        if ! git -C "${repo_dir}" fetch --quiet "${remote_name}"; then
            warn "git fetch failed for ${label} (${remote_name}); skipping."
            return 1
        fi
    fi

    local local_sha remote_sha
    local_sha="$(git -C "${repo_dir}" rev-parse HEAD)"
    remote_sha="$(git -C "${repo_dir}" rev-parse "${upstream_ref}")"

    if [[ "${local_sha}" == "${remote_sha}" ]]; then
        return 0
    fi

    # Verify fast-forward is possible before modifying anything
    if ! git -C "${repo_dir}" merge-base --is-ancestor "${local_sha}" "${remote_sha}"; then
        warn "${label}: local HEAD (${local_sha:0:7}) has diverged from ${upstream_ref} (${remote_sha:0:7}); manual merge required."
        return 1
    fi

    local commit_count
    commit_count="$(git -C "${repo_dir}" rev-list --count "${local_sha}..${remote_sha}")"
    log "${label}: ${commit_count} new commit(s) available (${local_sha:0:7} -> ${remote_sha:0:7} on ${upstream_ref})."

    UPDATED_REPO_PATHS+=("${repo_dir}")
    UPDATED_REPO_OLD_SHAS+=("${local_sha}")
    UPDATED_REPO_TARGETS+=("${upstream_ref}")
    return 0
}

# Check main repository (abort if main repo itself is dirty or fetch fails)
if ! check_repo_for_updates "${REPO_ROOT}" "Anagnorisis" "${BRANCH}"; then
    die "Cannot safely check main repository for updates."
fi

# Check external module repositories under modules/*/ (each independent .git)
if [[ "${CHECK_MODULES}" == "true" && -d "${REPO_ROOT}/modules" ]]; then
    for mod_dir in "${REPO_ROOT}/modules"/*/; do
        [[ -d "${mod_dir}" ]] || continue
        mod_name="$(basename "${mod_dir}")"
        # Skip internal/template folders prefixed with '_'
        [[ "${mod_name}" == _* ]] && continue
        # Only inspect folders that are independent git repositories (or submodules)
        if [[ -e "${mod_dir}/.git" ]]; then
            check_repo_for_updates "${mod_dir%/}" "module/${mod_name}" "" || true
        fi
    done
fi

PENDING_SWAP=false
if has_pending_image_swap; then
    PENDING_SWAP=true
    log "Detected a newer image (${IMAGE_NAME}) already built and awaiting container restart."
fi

if [[ ${#UPDATED_REPO_PATHS[@]} -eq 0 && "${PENDING_SWAP}" == "false" && "${FORCE}" == "false" ]]; then
    log "Already up to date (Anagnorisis + external modules)."
    exit 0
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    log "Dry run complete — ${#UPDATED_REPO_PATHS[@]} repo(s) have updates; pending_swap=${PENDING_SWAP}."
    exit 0
fi

# ── Rollback helper (restores all pulled repos + previous Docker image) ──────
HAVE_ROLLBACK_IMAGE=false
PULLED_COUNT=0

rollback_git_repos() {
    local i
    for (( i=0; i<PULLED_COUNT; i++ )); do
        local rpath="${UPDATED_REPO_PATHS[$i]}"
        local old_sha="${UPDATED_REPO_OLD_SHAS[$i]}"
        warn "Rolling back git repo ${rpath} -> ${old_sha:0:7}..."
        git -C "${rpath}" reset --hard --quiet "${old_sha}" || true
    done
}

rollback_full() {
    rollback_git_repos
    if [[ "${HAVE_ROLLBACK_IMAGE}" == "true" ]]; then
        warn "Restoring previous Docker image (${ROLLBACK_IMAGE} -> ${IMAGE_NAME})..."
        docker tag "${ROLLBACK_IMAGE}" "${IMAGE_NAME}" || true
        "${COMPOSE_CMD[@]}" up -d || true
    fi
}

# ── Step 2: Pull updates (fast-forward only) ─────────────────────────────────
if [[ ${#UPDATED_REPO_PATHS[@]} -gt 0 ]]; then
    for (( i=0; i<${#UPDATED_REPO_PATHS[@]}; i++ )); do
        rpath="${UPDATED_REPO_PATHS[$i]}"
        target="${UPDATED_REPO_TARGETS[$i]}"
        log "Pulling ${rpath} -> ${target}..."
        if ! git -C "${rpath}" merge --ff-only --quiet "${target}"; then
            warn "Fast-forward pull failed for ${rpath}."
            rollback_git_repos
            die "Aborted update; all repositories restored to previous commits."
        fi
        PULLED_COUNT=$((PULLED_COUNT + 1))
    done
fi

# ── Step 3: Tag rollback image & build new image while old container runs ────
NEED_BUILD=false
if [[ ${#UPDATED_REPO_PATHS[@]} -gt 0 || "${FORCE}" == "true" ]]; then
    NEED_BUILD=true
fi

if [[ "${NEED_BUILD}" == "true" ]]; then
    if docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
        docker tag "${IMAGE_NAME}" "${ROLLBACK_IMAGE}"
        HAVE_ROLLBACK_IMAGE=true
        log "Tagged current image as ${ROLLBACK_IMAGE} for safety rollback."
    fi

    log "Building updated Docker image (${IMAGE_NAME}) while live container continues serving..."
    if ! "${COMPOSE_CMD[@]}" build; then
        warn "Docker image build failed! Live container was NOT touched."
        rollback_git_repos
        die "Update aborted and git repositories rolled back."
    fi
    log "Docker image built successfully."
fi

# ── Step 4: Wait until important processes finish before restarting ──────────
if container_is_running && [[ "${FORCE}" == "false" && "${WAIT_TIMEOUT}" -gt 0 ]]; then
    elapsed=0
    while true; do
        status_json="$(query_internal_status || true)"
        if [[ -z "${status_json}" ]]; then
            # Older image before /internal/status was added, or server not responding
            log "Could not query /internal/status (older image or still starting); proceeding with restart."
            break
        fi

        busy_info="$(python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
except Exception:
    print("OK")
    sys.exit(0)
if d.get("busy"):
    reasons = d.get("busy_reasons") or ["busy"]
    print("BUSY:" + "; ".join(str(r) for r in reasons))
else:
    print("IDLE")
' "${status_json}")"

        if [[ "${busy_info}" != BUSY:* ]]; then
            log "Instance is idle — safe to restart."
            break
        fi

        if (( elapsed >= WAIT_TIMEOUT )); then
            warn "Instance is still busy after ${WAIT_TIMEOUT}s (${busy_info#BUSY:})."
            log "Deferring restart to the next scheduled run so active work is not interrupted."
            exit 0
        fi

        log "Waiting for important process to finish before restart (${busy_info#BUSY:}) [${elapsed}/${WAIT_TIMEOUT}s]..."
        sleep "${POLL_INTERVAL}"
        elapsed=$((elapsed + POLL_INTERVAL))
    done
fi

# ── Step 5: Safe online SQLite backup of project.db before container swap ────
backup_database() {
    local cfg_host_dir=""
    cfg_host_dir="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/mnt/project_config"}}{{.Source}}{{end}}{{end}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
    if [[ -z "${cfg_host_dir}" ]]; then
        cfg_host_dir="$("${COMPOSE_CMD[@]}" config 2>/dev/null \
            | awk '/source:/{s=$2} /target: \/mnt\/project_config/{print s; exit}' | tr -d '"' || true)"
    fi

    local db_file="${cfg_host_dir}/database/project.db"
    if [[ -z "${cfg_host_dir}" || ! -f "${db_file}" ]]; then
        return 0
    fi

    local backup_dir="${cfg_host_dir}/database/backups"
    mkdir -p "${backup_dir}"
    local short_sha ts dst
    short_sha="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
    ts="$(date '+%Y%m%d_%H%M%S')"
    dst="${backup_dir}/project_pre_update_${ts}_${short_sha}.db"

    log "Backing up project.db -> ${dst}..."
    if python3 -c '
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=30)
dst = sqlite3.connect(sys.argv[2])
with dst:
    src.backup(dst)
dst.close()
src.close()
' "${db_file}" "${dst}"; then
        # Prune older auto-update backups beyond KEEP_BACKUPS
        if [[ "${KEEP_BACKUPS}" -gt 0 ]]; then
            mapfile -t old_backups < <(ls -1t "${backup_dir}"/project_pre_update_*.db 2>/dev/null | tail -n +"$((KEEP_BACKUPS + 1))" || true)
            for old_b in "${old_backups[@]}"; do
                rm -f "${old_b}"
            done
        fi
    else
        warn "Could not create pre-update DB backup (continuing anyway)."
        rm -f "${dst}" || true
    fi
}

backup_database

# ── Step 6: Swap container & verify health (with automatic rollback) ─────────
log "Restarting ${SERVICE_NAME} (${CONTAINER_NAME}) with updated image..."
if ! "${COMPOSE_CMD[@]}" up -d; then
    warn "docker compose up -d failed!"
    rollback_full
    die "Rolled back after container start failure."
fi

log "Waiting up to ${HEALTH_TIMEOUT}s for ${CONTAINER_NAME} to finish initializing..."
health_elapsed=0
healthy=false
while (( health_elapsed < HEALTH_TIMEOUT )); do
    if ! container_is_running; then
        warn "Container ${CONTAINER_NAME} exited unexpectedly during startup!"
        docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
        break
    fi

    status_json="$(query_internal_status || true)"
    if [[ -n "${status_json}" ]]; then
        is_ready="$(python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
    print("yes" if d.get("ok") and d.get("ready") else "no")
except Exception:
    print("no")
' "${status_json}")"
        if [[ "${is_ready}" == "yes" ]]; then
            healthy=true
            break
        fi
    fi

    sleep 3
    health_elapsed=$((health_elapsed + 3))
done

if [[ "${healthy}" != "true" ]]; then
    warn "Updated container did not become ready within ${HEALTH_TIMEOUT}s!"
    docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
    rollback_full
    die "Update failed health check and was rolled back to the previous working version."
fi

NEW_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"
log "Update complete! ${CONTAINER_NAME} is healthy on commit ${NEW_SHA}."
