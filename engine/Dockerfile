FROM python:3.14-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml .python-version uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project || uv sync --no-dev --no-install-project

COPY aimee ./aimee
COPY scripts ./scripts
RUN uv sync --frozen --no-dev || uv sync --no-dev

CMD ["uv", "run", "--no-dev", "aimee-engine"]
