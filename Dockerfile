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

# Install torch with selected backend (CUDA, ROCm or CPU)
ARG GPU_BACKEND=cuda
RUN case "$GPU_BACKEND" in \
      cuda) IDX=https://download.pytorch.org/whl/cu124 ;; \
      rocm) IDX=https://download.pytorch.org/whl/rocm6.2 ;; \
      cpu)  IDX=https://download.pytorch.org/whl/cpu ;; \
      *) echo "GPU_BACKEND must be cuda, rocm or cpu, got '$GPU_BACKEND'" >&2; exit 1 ;; \
    esac \
 && pip install --no-cache-dir torch torchvision torchaudio --index-url "$IDX"

# Copy and install main requirements
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy and install module-specific requirements
# Change MODULE_REQS_CACHE_BUST value to force reinstall: --build-arg MODULE_REQS_CACHE_BUST=$(date +%s)
ARG MODULE_REQS_CACHE_BUST=1
COPY modules/ /tmp/module_reqs/
RUN find /tmp/module_reqs/ -name 'requirements.txt' -exec pip install --no-cache-dir -r {} \; || true

# The engine is a pip package like any other dependency, installed here rather
# than found by accident on sys.path.
#
# Installed editable, and from /app specifically: the repository is bind-mounted
# there at runtime, so the path pip records resolves to the working tree and the
# `anagnorisis` / `anag` commands, `pip show` and imports all behave normally
# while still running the code you are editing. Only pyproject.toml is read at
# build time, so this copy is not what ends up being imported.
#
# --no-deps is load-bearing. The package declares plain `torch`, which now
# resolves to a CUDA 13 build on PyPI and would replace the cu124 wheels
# installed above. Dependencies are this image's job; the package only
# contributes its own code.
COPY anagnorisis_core/ /app/anagnorisis_core/
RUN pip install --no-cache-dir --no-deps -e /app/anagnorisis_core
#
# The no-Flask boundary is enforced by anagnorisis_core/tests/test_core_boundary.py,
# which fails if anything under the package imports `src.`, Flask or SQLAlchemy.
# It used to be backed by an annotator image that installed the package with no
# Flask present; the data server runs the command line directly now, so the test
# is the whole of it.

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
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
COPY wiki/ ./wiki/
COPY anagnorisis_core/ ./anagnorisis_core/

# Runtime writable mount points owned by the non-root user
RUN mkdir -p /app/logs /app/models /mnt/project_config /mnt/media \
 && chown -R anagnorisis:anagnorisis /app/logs /app/models /mnt/project_config /mnt/media

USER anagnorisis

# Expose the application port
EXPOSE 5001

CMD ["bash", "-c", "mkdir -p /app/logs && /venv/bin/python app.py > /app/logs/${CONTAINER_NAME:-container}_log.txt 2>&1"]