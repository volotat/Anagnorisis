# ── Stage 1: builder ─────────────────────────────────────────────────────────
# python:3.10-slim-bookworm already includes Python 3.10 + pip + venv.
# Build tools (gcc, git, etc.) are installed here and discarded after this stage.
FROM python:3.10-slim-bookworm AS builder

ENV DEBIAN_FRONTEND=noninteractive

# Install build-only system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python3 -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Upgrade pip and install PyTorch with CUDA support
# PyTorch CUDA wheels bundle their own libcudart/cuBLAS, so no CUDA base image needed.
RUN pip install --no-cache-dir --upgrade pip

# Install torch with selected backend (CUDA, ROCm or CPU).
# Note: rocm6.2 stopped receiving PyTorch wheels at 2.5.1, which transformers>=5.5
# rejects (requires PyTorch >= 2.6). rocm6.4 ships matching PyTorch 2.9.x wheels.
# Set PYTORCH_INDEX_URL in docker-compose.override.yaml to override the wheel
# index for a specific host driver (e.g. rocm6.2.4, rocm7.1, cu126, cu128).
ARG GPU_BACKEND=cuda
ARG PYTORCH_INDEX_URL=""
RUN if [ -n "$PYTORCH_INDEX_URL" ]; then \
      IDX="$PYTORCH_INDEX_URL"; \
    else \
      case "$GPU_BACKEND" in \
        cuda) IDX=https://download.pytorch.org/whl/cu124 ;; \
        rocm) IDX=https://download.pytorch.org/whl/rocm6.4 ;; \
        cpu)  IDX=https://download.pytorch.org/whl/cpu ;; \
        *) echo "GPU_BACKEND must be cuda, rocm or cpu, got '$GPU_BACKEND'" >&2; exit 1 ;; \
      esac; \
    fi \
 && pip install --no-cache-dir torch torchvision torchaudio --index-url "$IDX"

# Copy and install main requirements
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Fail fast at build time if transformers disables PyTorch due to a version
# mismatch (so broken images are caught during build rather than on boot).
RUN python -c "import torch, transformers; assert transformers.utils.is_torch_available(), f'transformers {transformers.__version__} rejected torch {torch.__version__}'; print(f'Verified torch {torch.__version__} with transformers {transformers.__version__}')"

# ── Stage 2: module-reqs ─────────────────────────────────────────────────────
# Extract ONLY modules/*/requirements.txt into /reqs/ so BuildKit's content
# cache keeps the heavy /venv layer and pip install 100% cached whenever regular
# .py/.html/.js files under modules/ change. Adding or updating an external
# module's requirements.txt automatically invalidates only the small module pip
# step in the runtime stage below.
FROM python:3.10-slim-bookworm AS module-reqs
COPY modules/ /tmp/modules/
RUN mkdir -p /reqs \
 && find /tmp/modules -maxdepth 2 -name 'requirements.txt' -exec sh -c \
      'for f; do d=$(basename "$(dirname "$f")"); cp "$f" "/reqs/${d}_requirements.txt"; done' _ {} + \
 && rm -rf /tmp/modules

# ── Stage 3: runtime ─────────────────────────────────────────────────────────
# Clean slim image — only runtime system libs + the pre-built /venv from above.
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install runtime system dependencies and Node.js 20 in one layer
# Node.js is required at runtime by yt-dlp for JS challenge solving.
# gcc is required at runtime by triton (bitsandbytes dep) for JIT CUDA kernel compilation.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsm6 \
    libxext6 \
    curl \
    ca-certificates \
    gcc \
    libc6-dev \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Copy the fully built virtual environment from the builder stage
COPY --from=builder /venv /venv

ENV VENV_PATH=/venv
ENV PATH="/venv/bin:$PATH"

# Install module-specific requirements (only re-runs if a module's
# requirements.txt actually changed; Change MODULE_REQS_CACHE_BUST to force
# reinstall: --build-arg MODULE_REQS_CACHE_BUST=$(date +%s)).
ARG MODULE_REQS_CACHE_BUST=1
COPY --from=module-reqs /reqs/ /tmp/module_reqs/
RUN find /tmp/module_reqs/ -name '*_requirements.txt' -exec pip install --no-cache-dir -r {} \; || true \
 && rm -rf /tmp/module_reqs

# Create a non-root user for running the application (default UID/GID 1000
# matches typical Linux host ownership for mounted media/config volumes).
ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd -g "${APP_GID}" anagnorisis \
 && useradd -m -u "${APP_UID}" -g "${APP_GID}" -s /bin/bash anagnorisis

WORKDIR /app

# Bake application code into the image as root-owned (read-only to the non-root
# runtime user) so the container never needs a read-write bind mount of the host
# repository. Developers who want live code reload can layer docker-compose.dev.yaml.
COPY app.py config.yaml README.md ./
COPY src/ ./src/
COPY modules/ ./modules/
COPY static/ ./static/
COPY clients/webapp/ ./clients/webapp/
COPY clients/tv-web/ ./clients/tv-web/
COPY wiki/ ./wiki/
COPY anagnorisis_core/ ./anagnorisis_core/

# The engine is a pip package like any other dependency, installed here rather
# than found by accident on sys.path.
#
# Installed editable from /app/anagnorisis_core (with --no-deps and
# --no-build-isolation so it stays 100% offline and never overwrites the cu124
# torch wheels installed in builder). Because setuptools is already in /venv,
# this takes ~1 second and leaves the 6+ GB /venv layer above completely cached
# whenever anagnorisis_core code changes.
#
# The no-Flask boundary is enforced by anagnorisis_core/tests/test_core_boundary.py,
# which fails if anything under the package imports `src.`, Flask or SQLAlchemy.
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /app/anagnorisis_core

# Runtime writable mount points owned by the non-root user
RUN mkdir -p /app/logs /app/models /mnt/project_config /mnt/media \
 && chown -R anagnorisis:anagnorisis /app/logs /app/models /mnt/project_config /mnt/media

USER anagnorisis

# Expose the application port
EXPOSE 5001

CMD ["bash", "-c", "mkdir -p /app/logs && /venv/bin/python app.py > /app/logs/${CONTAINER_NAME:-container}_log.txt 2>&1"]