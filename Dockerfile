FROM python:3.11-slim AS base

# System deps for any compiled packages and TLS roots for httpx.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv (the project's package manager).
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Dependency layer first for cache efficiency.
COPY pyproject.toml README.md ./
RUN uv sync --extra dev 2>/dev/null || uv sync --extra dev

# Application code.
COPY agent ./agent
COPY tasks ./tasks
COPY tests ./tests
COPY run.py ./

# Output directory for reports written under `out/`.
RUN mkdir -p /app/out

# Non-root user.
RUN useradd -m -u 1000 agent && chown -R agent:agent /app
USER agent

ENTRYPOINT ["uv", "run", "python", "run.py"]
CMD ["--eval"]
