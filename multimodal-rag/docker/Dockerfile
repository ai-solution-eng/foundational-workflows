# syntax=docker/dockerfile:1
# (the syntax directive above is required for ADD --checksum below — P2-28)
# P2-33 (2026-11-20 audit): the shipped interpreter must be the interpreter CI
# tests. CI (faithfulness-gate) runs Python 3.14 and pyproject floors 3.14 —
# the image had drifted to 3.14, so NOTHING tested the shipped interpreter and
# 3.14-only behaviour (the qdrant-client asyncio deprecation warning) was
# invisible to CI. If the image ever moves again, move CI in the same commit.
FROM python:3.14.10-slim-trixie@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b AS builder

WORKDIR /app

# Build deps (gcc for webrtcvad C extension)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/*

# Install all runtime dependencies
COPY docker/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download Qwen tokenizer for token-count chunking
# P2-28 (2026-11-20 audit): the tokenizer bytes define every chunk token
# count — they are load-bearing, so the download is pinned with --checksum
# (a mutated upstream now FAILS the build instead of silently changing
# chunking; the build becomes hermetic/replayable). The checksum is a build
# ARG: fill or bump it by fetching the file ONCE out-of-band and hashing —
#   curl -fsSL https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/resolve/main/tokenizer.json | sha256sum
# — then build with --build-arg QWEN_TOKENIZER_SHA256=sha256:<hex>.
# The default is the VERIFIED hash (see the pin note below), so a plain
# 'docker build' is hermetic and reproducible. If upstream ever changes the
# file the build fails with a digest mismatch rather than silently shipping
# different tokenizer bytes — that is the point, not a bug.
# PINNED 2026-11-20. sha256 of Qwen/Qwen3-VL-Embedding-8B tokenizer.json
# (11,423,705 bytes); byte-identical to the FP8 repo's copy, independently
# recorded by three prior runtime-evidence sessions. Re-pin ONLY when the
# upstream file legitimately changes, using the curl|sha256sum recipe above.
ARG QWEN_TOKENIZER_SHA256=sha256:def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a
# syntax>=1.6 is required for ADD --checksum on remote URLs.
ADD --checksum=${QWEN_TOKENIZER_SHA256} https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/resolve/main/tokenizer.json /app/tokenizer.json

COPY src/ src/

ENV PYTHONPATH=/app/src

FROM python:3.14.10-slim-trixie@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates ffmpeg tesseract-ocr && \
    rm -rf /var/lib/apt/lists/*

# Create non-root user (UID/GID 1000)
RUN groupadd -g 1000 app && \
    useradd -u 1000 -g app -m -s /bin/bash app && \
    mkdir -p /data && chown app:app /data

COPY --from=builder /usr/local/lib/python3.14/site-packages /usr/local/lib/python3.14/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app /app
RUN chmod -R a+rX /app

# Ensure tokenizer.json (downloaded as root in builder) is world-readable
RUN chmod 644 /app/tokenizer.json

ENV PYTHONPATH=/app/src
ENV PYTHONDONTWRITEBYTECODE=1

USER 1000

EXPOSE 8000

ENTRYPOINT ["python", "-m", "multimodal_rag.api_server"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
