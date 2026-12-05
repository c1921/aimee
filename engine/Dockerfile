FROM python:3.14-slim-bookworm

ARG INSTALL_FFMPEG=0
RUN if [ "$INSTALL_FFMPEG" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*; \
    fi

ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV UV_DEFAULT_INDEX=${PIP_INDEX_URL}

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml .python-version uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project || uv sync --no-dev --no-install-project

COPY aimee ./aimee
COPY scripts ./scripts
RUN uv sync --frozen --no-dev || uv sync --no-dev

CMD ["uv", "run", "--no-dev", "aimee-engine"]
