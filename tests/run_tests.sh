#!/usr/bin/env bash
# =============================================================================
# Anagnorisis — Human-Friendly Test Runner
# =============================================================================
# Runs every test tier inside Docker using the exact production environment:
#
#   ./tests/run_tests.sh fast          CPU unit, engine, and security tests (default)
#   ./tests/run_tests.sh smoke         Real-app route smoke tests (GET routes != 500)
#   ./tests/run_tests.sh gpu           Tier 2 GPU ML model tests (embedder, descriptor, evaluator)
#   ./tests/run_tests.sh clean         Fresh git-clone Docker build + empty project_config boot test
#   ./tests/run_tests.sh all           Run fast + smoke + gpu (+ clean if --with-clean is passed)
#   ./tests/run_tests.sh build         Rebuild base (anagnorisis:cuda) + test (anagnorisis-test) images
#
# Extra flags for `clean`:
#   --working-tree     Test current tracked files (including uncommitted edits) instead of git HEAD
#   --fresh-models     Use an empty /app/models dir to verify HuggingFace downloads from scratch
#   --keep             Keep the clean container running so you can inspect it in your browser
#
# Any extra arguments after `fast` or `gpu` are forwarded straight to pytest, e.g.:
#   ./tests/run_tests.sh fast tests/test_security_path_traversal.py -v
#   ./tests/run_tests.sh gpu -k TestOmniEmbedderGPU
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_TEST=(docker compose -f "${REPO_ROOT}/tests/docker-compose.test.yml")
BASE_IMAGE="${ANAGNORISIS_BASE_IMAGE:-anagnorisis:cuda}"

print_help() {
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

ensure_images() {
    local force_build="${1:-false}"

    if [[ "${force_build}" == "true" ]] || ! docker image inspect "${BASE_IMAGE}" >/dev/null 2>&1; then
        echo "==> Building base application image (${BASE_IMAGE})..."
        (cd "${REPO_ROOT}" && docker compose build)
    fi

    if [[ "${force_build}" == "true" ]] || ! docker image inspect "anagnorisis-test:latest" >/dev/null 2>&1; then
        echo "==> Building thin test image (layered on ${BASE_IMAGE})..."
        "${COMPOSE_TEST[@]}" build
    fi
}

run_fast() {
    ensure_images false
    echo "==> Running fast CPU + engine + security tests..."
    if [[ $# -gt 0 ]]; then
        "${COMPOSE_TEST[@]}" run --rm anagnorisis-test pytest -o cache_dir=/tmp/pytest_cache "$@"
    else
        "${COMPOSE_TEST[@]}" run --rm anagnorisis-test pytest -o cache_dir=/tmp/pytest_cache -q
    fi
}

run_smoke() {
    ensure_images false
    echo "==> Running real-app route smoke tests..."
    # test_routes_smoke.py starts real app background threads, so run it in its
    # own short-lived container with a safety timeout.
    "${COMPOSE_TEST[@]}" run --rm \
        -e ANAGNORISIS_ROUTE_TESTS=1 \
        anagnorisis-test \
        pytest -o cache_dir=/tmp/pytest_cache tests/test_routes_smoke.py -v "$@"
}

run_gpu() {
    ensure_images false
    echo "==> Running Tier 2 GPU ML model tests (pytest -m gpu)..."
    "${COMPOSE_TEST[@]}" run --rm anagnorisis-test pytest -o cache_dir=/tmp/pytest_cache -m gpu -v "$@"
}

_CLEAN_CONTAINER=""
_CLEAN_TMP_DIR=""

cleanup_clean() {
    if [[ -n "${_CLEAN_CONTAINER}" ]]; then
        echo "==> Cleaning up clean-install container (${_CLEAN_CONTAINER})..."
        docker rm -f "${_CLEAN_CONTAINER}" >/dev/null 2>&1 || true
        _CLEAN_CONTAINER=""
    fi
    if [[ -n "${_CLEAN_TMP_DIR}" && -d "${_CLEAN_TMP_DIR}" ]]; then
        rm -rf "${_CLEAN_TMP_DIR}"
        _CLEAN_TMP_DIR=""
    fi
}

run_clean() {
    local use_working_tree=false
    local fresh_models=false
    local keep_running=false
    local port="${CLEAN_TEST_PORT:-5099}"
    local container_name="anagnorisis-clean-test"
    local image_name="anagnorisis:clean-test"

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --working-tree) use_working_tree=true; shift ;;
            --fresh-models) fresh_models=true; shift ;;
            --keep)         keep_running=true; shift ;;
            -h|--help)      print_help; return 0 ;;
            *) echo "Unknown option for clean: $1" >&2; exit 2 ;;
        esac
    done

    local tmp_dir
    tmp_dir="$(mktemp -d -t anagnorisis-clean-XXXXXX)"
    _CLEAN_CONTAINER="${container_name}"
    _CLEAN_TMP_DIR="${tmp_dir}"
    trap cleanup_clean EXIT

    local repo_dir="${tmp_dir}/repo"
    local cfg_dir="${tmp_dir}/project_config"
    local logs_dir="${tmp_dir}/logs"
    local media_dir="${tmp_dir}/media"
    local models_mount=""

    mkdir -p "${repo_dir}" "${cfg_dir}" "${logs_dir}" \
             "${media_dir}/images/Demo" \
             "${media_dir}/music/Demo" \
             "${media_dir}/text/Demo" \
             "${media_dir}/videos/Demo"

    # 1. Export a genuine clean copy of the git repository (no untracked or
    #    gitignored files, no private extensions, no personal configs).
    if [[ "${use_working_tree}" == "true" ]]; then
        echo "==> Exporting tracked + new non-ignored working-tree files into ${repo_dir}..."
        (
            cd "${REPO_ROOT}"
            git ls-files --cached --others --exclude-standard -z \
                | while IFS= read -r -d '' f; do
                    [[ -e "$f" ]] && printf '%s\0' "$f"
                  done \
                | tar --null -T - -cf - \
                | tar -x -C "${repo_dir}"
        )
    else
        echo "==> Exporting clean git HEAD archive into ${repo_dir}..."
        if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain)" ]]; then
            echo "    Note: you have uncommitted edits. Testing committed HEAD."
            echo "    (Pass --working-tree to test uncommitted tracked edits.)"
        fi
        git -C "${REPO_ROOT}" archive --format=tar HEAD | tar -x -C "${repo_dir}"
    fi

    # 2. Populate small checked-in sample media so every module sees real files.
    cp "${repo_dir}/modules/images/engine_test_data/"*.jpeg "${media_dir}/images/Demo/" 2>/dev/null || true
    cp "${repo_dir}/modules/music/engine_test_data/"*.wav "${media_dir}/music/Demo/" 2>/dev/null || true
    cp "${repo_dir}/modules/text/engine_test_data/"*.txt "${media_dir}/text/Demo/" 2>/dev/null || true
    cp "${repo_dir}/src/omnidescriptor_test_data/test_video.mp4" "${media_dir}/videos/Demo/" 2>/dev/null || true

    # 3. Reuse host ./models read-only by default (fast), or test empty models dir.
    if [[ "${fresh_models}" == "true" ]]; then
        mkdir -p "${tmp_dir}/models"
        models_mount="${tmp_dir}/models:/app/models"
        echo "==> Using EMPTY /app/models (--fresh-models): weights will download from scratch."
    else
        models_mount="${REPO_ROOT}/models:/app/models:ro"
        echo "==> Mounting host ./models read-only (pass --fresh-models to test weight downloads)."
    fi

    # 4. Build the production Docker image strictly from the clean checkout.
    echo "==> Building Docker image (${image_name}) from clean checkout..."
    local build_args=()
    if [[ "$(id -u)" != "1000" || "$(id -g)" != "1000" ]]; then
        build_args=(--build-arg "APP_UID=$(id -u)" --build-arg "APP_GID=$(id -g)")
    fi
    docker build "${build_args[@]}" -t "${image_name}" "${repo_dir}"

    # 5. Start the clean container against the completely empty project_config.
    docker rm -f "${container_name}" >/dev/null 2>&1 || true

    local gpu_args=()
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_args=(--gpus all)
    fi

    echo "==> Booting clean container on http://127.0.0.1:${port} ..."
    docker run -d \
        --name "${container_name}" \
        "${gpu_args[@]}" \
        --cap-drop ALL \
        --security-opt no-new-privileges:true \
        -p "127.0.0.1:${port}:5001" \
        -e RUNNING_IN_DOCKER=true \
        -e CONTAINER_NAME="${container_name}" \
        -v "${cfg_dir}:/mnt/project_config" \
        -v "${logs_dir}:/app/logs" \
        -v "${models_mount}" \
        -v "${media_dir}/images:/mnt/media/images:ro" \
        -v "${media_dir}/music:/mnt/media/music:ro" \
        -v "${media_dir}/text:/mnt/media/text:ro" \
        -v "${media_dir}/videos:/mnt/media/videos:ro" \
        "${image_name}" >/dev/null

    local log_file="${logs_dir}/${container_name}_log.txt"
    local max_wait=120
    if [[ "${fresh_models}" == "true" ]]; then
        max_wait=900
    fi

    echo "==> Waiting for all modules to finish initializing (up to ${max_wait}s)..."
    local elapsed=0
    local ready=false
    while (( elapsed < max_wait )); do
        if [[ "$(docker inspect -f '{{.State.Running}}' "${container_name}" 2>/dev/null || echo false)" != "true" ]]; then
            echo "ERROR: Clean container exited unexpectedly!" >&2
            docker inspect -f 'ExitCode={{.State.ExitCode}} Error={{.State.Error}}' "${container_name}" >&2 || true
            docker logs "${container_name}" 2>&1 | tail -n 40 >&2 || true
            [[ -f "${log_file}" ]] && tail -n 80 "${log_file}" >&2
            return 1
        fi
        if [[ -f "${log_file}" ]] && grep -q "All extensions initialized." "${log_file}"; then
            # On a brand-new empty DB, / redirects to /setup and /setup answers 200
            if curl -fsS "http://127.0.0.1:${port}/setup" >/dev/null 2>&1; then
                ready=true
                break
            fi
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    if [[ "${ready}" != "true" ]]; then
        echo "ERROR: Clean instance did not become ready within ${max_wait}s." >&2
        [[ -f "${log_file}" ]] && tail -n 80 "${log_file}" >&2
        return 1
    fi

    # 6. Verify fresh unauthenticated lockdown, then complete /setup as initial Admin
    #    and verify all core + admin routes return HTTP 200.
    echo "==> Verifying initial lockdown (/ -> /setup, unauthenticated /socket.io -> 401)..."
    local root_status
    root_status="$(curl -s -o /dev/null -w '%{http_code}' -H 'Accept: text/html' "http://127.0.0.1:${port}/")"
    if [[ "${root_status}" != "302" ]]; then
        echo "ERROR: Expected unauthenticated / to redirect (302) to /setup, got ${root_status}" >&2
        return 1
    fi
    local sio_unauth
    sio_unauth="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/socket.io/?EIO=4&transport=polling")"
    if [[ "${sio_unauth}" != "401" ]]; then
        echo "ERROR: Expected unauthenticated /socket.io to return 401, got ${sio_unauth}" >&2
        return 1
    fi
    echo "    OK  302  / (redirects to /setup before first admin exists)"
    echo "    OK  401  /socket.io (blocked before login)"

    local cookie_jar="${tmp_dir}/cookies.txt"
    local setup_html="${tmp_dir}/setup.html"
    curl -fsS -c "${cookie_jar}" "http://127.0.0.1:${port}/setup" -o "${setup_html}"
    local csrf_token
    csrf_token="$(sed -n 's/.*name="csrf_token" value="\([^"]*\)".*/\1/p' "${setup_html}" | head -n 1)"
    if [[ -z "${csrf_token}" ]]; then
        echo "ERROR: Could not extract CSRF token from /setup page." >&2
        return 1
    fi

    echo "==> Completing one-time /setup as initial Admin (username: cleanadmin)..."
    local setup_post_status
    setup_post_status="$(curl -s -o /dev/null -w '%{http_code}' \
        -b "${cookie_jar}" -c "${cookie_jar}" \
        -X POST \
        --data-urlencode "csrf_token=${csrf_token}" \
        --data-urlencode "username=cleanadmin" \
        --data-urlencode "display_name=Clean Admin" \
        --data-urlencode "password=clean-test-pass-123" \
        --data-urlencode "confirm_password=clean-test-pass-123" \
        "http://127.0.0.1:${port}/setup")"
    if [[ "${setup_post_status}" != "302" ]]; then
        echo "ERROR: POST /setup returned HTTP ${setup_post_status} (expected 302)" >&2
        tail -n 60 "${log_file}" >&2
        return 1
    fi
    echo "    OK  302  POST /setup (created initial Admin & signed in)"

    echo "==> Checking core + admin routes as signed-in Admin..."
    local routes=("/" "/files" "/images" "/music" "/text" "/videos" "/train" "/account" "/admin" "/wiki/change_history.md")
    for route in "${routes[@]}"; do
        local body_file="${tmp_dir}/resp.html"
        local status
        status="$(curl -s -b "${cookie_jar}" -o "${body_file}" -w '%{http_code}' "http://127.0.0.1:${port}${route}")"
        if [[ "${status}" != "200" ]]; then
            echo "ERROR: Route ${route} returned HTTP ${status} (expected 200)" >&2
            tail -n 60 "${log_file}" >&2
            return 1
        fi
        if grep -q "module_ready_" "${body_file}"; then
            echo "ERROR: Route ${route} is still serving loading.html after init completed!" >&2
            tail -n 60 "${log_file}" >&2
            return 1
        fi
        echo "    OK  200  ${route}"
    done

    # Verify authenticated Socket.IO polling (200) and real WebSocket upgrade (101)
    # through Gunicorn gthread + simple-websocket + _SocketIOSecurityMiddleware.
    local sio_poll
    sio_poll="$(curl -s -b "${cookie_jar}" -o /dev/null -w '%{http_code}' \
        "http://127.0.0.1:${port}/socket.io/?EIO=4&transport=polling")"
    if [[ "${sio_poll}" != "200" ]]; then
        echo "ERROR: Authenticated /socket.io polling returned HTTP ${sio_poll} (expected 200)" >&2
        tail -n 60 "${log_file}" >&2
        return 1
    fi
    local sio_ws
    sio_ws="$(curl -s --max-time 3 -b "${cookie_jar}" -o /dev/null -w '%{http_code}' \
        -H "Connection: Upgrade" \
        -H "Upgrade: websocket" \
        -H "Sec-WebSocket-Version: 13" \
        -H "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==" \
        "http://127.0.0.1:${port}/socket.io/?EIO=4&transport=websocket" || true)"
    if [[ "${sio_ws}" != "101" ]]; then
        echo "ERROR: Authenticated /socket.io WebSocket upgrade returned HTTP ${sio_ws} (expected 101)" >&2
        tail -n 60 "${log_file}" >&2
        return 1
    fi
    if ! grep -q "Starting Anagnorisis with Gunicorn" "${log_file}"; then
        echo "ERROR: Expected server to boot with Gunicorn, not Werkzeug." >&2
        tail -n 40 "${log_file}" >&2
        return 1
    fi
    echo "    OK  200  /socket.io (polling) & 101 (WebSocket upgrade) on Gunicorn gthread"

    # 7. Verify fresh project_config & portable per-user artifacts were created cleanly.
    for required in \
        "${cfg_dir}/database/project.db" \
        "${cfg_dir}/config.yaml" \
        "${cfg_dir}/users/cleanadmin/memory" \
        "${cfg_dir}/users/cleanadmin/models" \
        "${cfg_dir}/users/cleanadmin/modules"; do
        if [[ ! -e "${required}" ]]; then
            echo "ERROR: Expected fresh path was not created: ${required}" >&2
            return 1
        fi
    done
    echo "    OK  Fresh database, config, and portable users/cleanadmin/ directories created."

    # 8. Scan container log for unhandled tracebacks or module init failures.
    if grep -qE "Traceback \(most recent call last\):|Error initializing" "${log_file}"; then
        echo "ERROR: Found Python traceback or module init error in clean instance log:" >&2
        grep -n -C 5 -E "Traceback \(most recent call last\):|Error initializing" "${log_file}" >&2
        return 1
    fi
    echo "    OK  Zero tracebacks or module initialization errors in log."

    echo "==> Clean-install check PASSED!"

    if [[ "${keep_running}" == "true" ]]; then
        echo ""
        echo "Clean instance is running at: http://127.0.0.1:${port}"
        echo "Log file:                     ${log_file}"
        read -r -p "Press Enter when finished testing in your browser to stop and clean up... "
    fi
}

cmd="${1:-fast}"
shift || true

case "${cmd}" in
    -h|--help|help)
        print_help
        ;;
    build)
        ensure_images true
        ;;
    fast)
        run_fast "$@"
        ;;
    smoke)
        run_smoke "$@"
        ;;
    gpu)
        run_gpu "$@"
        ;;
    clean)
        run_clean "$@"
        ;;
    all)
        with_clean=false
        for arg in "$@"; do
            if [[ "${arg}" == "--with-clean" ]]; then
                with_clean=true
            fi
        done
        run_fast
        run_smoke
        run_gpu
        if [[ "${with_clean}" == "true" ]]; then
            run_clean
        fi
        ;;
    *)
        echo "Unknown command: ${cmd}" >&2
        print_help >&2
        exit 2
        ;;
esac
