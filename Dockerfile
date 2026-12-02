FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DRAMA3_CACHE_DIR=/data/drama3_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    git \
    curl \
    cmake \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md cli.py ./
COPY configs ./configs
COPY core ./core
COPY runtime ./runtime
COPY training ./training
COPY server ./server

RUN uv venv /app/.venv --python 3.11 --link-mode=copy \
    && uv pip install --python /app/.venv/bin/python --link-mode=copy --no-cache -e .

ENV PATH="/app/.venv/bin:${PATH}"

EXPOSE 8080
CMD ["python", "cli.py", "serve", "--port", "8080"]
