# syntax=docker/dockerfile:1

# Submission image: the seven-method copilot as one JSON-lines stdio process.
#
# The harness starts this image as
#   docker run --rm -i --network none --pull never -v <data>:/data:ro [--gpus all] <image>
# and writes one request line to stdin.  One reply line per request goes to
# stdout; every log line goes to stderr.
#
# Pinning.
# - Every base image is pinned by a full tag and by a sha256 digest, so a moved
#   tag cannot change the build.
# - Python packages are pinned with "==" (tree-sitter pins come from
#   requirements.txt, with llama-cpp-python removed because it is not on PyPI
#   for this host).  llama-cpp-python 0.4.9+cu124 comes from the JamePeng
#   prebuilt CUDA wheel, so no CUDA toolchain is compiled here.
# - git and the few Debian runtime packages (ca-certificates, curl, libgomp1)
#   come from the pinned Debian release without an exact APT version.  Debian
#   removes old package versions from its mirrors, so an exact APT version
#   would break the build later.
# - The GGUF is downloaded at a pinned HuggingFace revision and verified
#   against models.lock (exact byte size and full SHA-256) during the build.
#   No model is downloaded at run time.
#
# CUDA runtime stage.  The JamePeng cu124 wheel links against libcudart,
# libcublas and libcublasLt from CUDA 12.4, so those shared libraries are
# copied from the pinned NVIDIA CUDA 12.4 runtime image.  The Python base is
# Debian with the exact Python 3.11 patch release that the cp311 wheel needs.

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04@sha256:517da2300c184c9999ec203c2665244bdebd3578d12fcc7065e83667932643d9 AS cuda

FROM python:3.11.18-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

LABEL org.opencontainers.image.title="asysment-submission" \
      org.opencontainers.image.description="Evidence-first AI interviewer, JSON-lines stdio entry point"

# Standard output is reserved for protocol replies.  Python and the native
# libraries must not print to it; keep all logging on standard error.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GIT_TERMINAL_PROMPT=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    INTERVIEWER_MODEL_PATH=/models/Qwen3-8B-Q4_K_M.gguf \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64:/usr/local/lib/python3.11/site-packages/nvidia/nccl/lib

# git is required: the system reads repository history.  curl downloads the
# wheel and the model at build time.  libgomp1 is needed by libggml-base.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA 12.4 runtime libraries required by the prebuilt wheel.  Wildcards copy
# both the versioned files and their .so.12 symlinks.
COPY --from=cuda /usr/local/cuda-12.4/targets/x86_64-linux/lib/libcudart.so.12* /usr/local/cuda/lib64/
COPY --from=cuda /usr/local/cuda-12.4/targets/x86_64-linux/lib/libcublas.so.12* /usr/local/cuda/lib64/
COPY --from=cuda /usr/local/cuda-12.4/targets/x86_64-linux/lib/libcublasLt.so.12* /usr/local/cuda/lib64/

# Tree-sitter pins are taken verbatim from requirements.txt.  The
# llama-cpp-python line is dropped because PyPI has no 0.4.9 build for this
# host; the prebuilt cu124 wheel is installed below instead.
COPY requirements.txt /tmp/requirements.txt
RUN python - <<'PY'
source = open('/tmp/requirements.txt', encoding='utf-8').read().splitlines()
keep = []
for line in source:
    text = line.split('#', 1)[0].strip()
    if not text:
        continue
    if text.split('==', 1)[0].strip() == 'llama-cpp-python':
        continue
    keep.append(text)
with open('/tmp/requirements-docker.txt', 'w', encoding='utf-8') as handle:
    handle.write('\n'.join(keep) + '\n')
PY

# Exact pins, including the transitive dependencies of the llama wheel
# (numpy, diskcache, jinja2, Pillow, typing-extensions, MarkupSafe) and nvidia
# NCCL, which libggml-cuda.so links against.  The wheel itself is installed
# with --no-deps so the resolver cannot pick newer, unpinned versions.
RUN pip install --no-cache-dir \
        --requirement /tmp/requirements-docker.txt \
        "MarkupSafe==3.0.2" \
        "Pillow==11.3.0" \
        "diskcache==5.6.3" \
        "jinja2==3.1.6" \
        "numpy==2.3.2" \
        "nvidia-nccl-cu12==2.21.5" \
        "typing-extensions==4.16.0" \
    && pip install --no-cache-dir --no-deps \
        "https://github.com/JamePeng/llama-cpp-python/releases/download/v0.4.9-cu124-linux-20261201/llama_cpp_python-0.4.9%2Bcu124-cp311-cp311-linux_x86_64.whl" \
    && rm -rf /tmp/requirements.txt /tmp/requirements-docker.txt /root/.cache

# Bake the primary model into the image.  The revision is pinned, the byte
# size and full SHA-256 are read from models.lock, and a mismatch fails the
# build.  No download happens at run time.
COPY models.lock /app/models.lock
RUN set -eu; \
    mkdir -p /models; \
    curl --fail --location --silent --show-error \
        --retry 5 --retry-delay 2 --retry-all-errors \
        --output "/models/Qwen3-8B-Q4_K_M.gguf.part" \
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf?download=true"; \
    mv "/models/Qwen3-8B-Q4_K_M.gguf.part" "/models/Qwen3-8B-Q4_K_M.gguf"; \
    python - <<'PY'
import hashlib
import json
import os
import sys

lock = json.load(open('/app/models.lock', encoding='utf-8'))
primary = lock['primary']
path = os.path.join('/models', primary['file'])

size = os.path.getsize(path)
if size != primary['size']:
    sys.stderr.write('model size mismatch: %d != %d\n' % (size, primary['size']))
    raise SystemExit(1)

digest = hashlib.sha256()
with open(path, 'rb') as handle:
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
        digest.update(block)
if digest.hexdigest() != primary['sha256']:
    sys.stderr.write(
        'model sha256 mismatch: %s != %s\n' % (digest.hexdigest(), primary['sha256'])
    )
    raise SystemExit(1)

sys.stdout.write(
    'model verified: %s bytes, sha256 %s\n' % (size, digest.hexdigest())
)
PY

# Runtime user.  The candidate data is mounted read-only from the host and is
# world-readable, so no write access under /data is needed.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /bin/bash app \
    && git config --system --add safe.directory '*' \
    && rm -rf /root/.cache /tmp/*

WORKDIR /app

# Copy only what the runtime needs: the entry point and the seven methods, the
# deterministic analysis packages, the harness, ranking assets and schemas.
# candidates/, tests/, examples/, docs/ and bonus/ are not copied.
COPY --chown=app:app copilot.py /app/copilot.py
COPY --chown=app:app interviewer /app/interviewer
COPY --chown=app:app harness /app/harness
COPY --chown=app:app ranking /app/ranking
COPY --chown=app:app schemas /app/schemas

USER app

# One JSON object per line in each direction.  No shell, no terminal.
ENTRYPOINT ["python", "/app/copilot.py"]
