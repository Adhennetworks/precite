FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libxml2-dev libxslt1-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --upgrade pip && pip install -e ".[api]" && pip install duckdb huggingface_hub

COPY src ./src
COPY configs ./configs
RUN pip install -e .

COPY docker/api/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Port par défaut (si PORT n'est pas définie). SnapDeploy injecte PORT.
ENV PORT=8000
EXPOSE ${PORT}

# Healthcheck dynamique : lit la variable PORT
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import os, httpx; httpx.get(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/health').raise_for_status()"

ENTRYPOINT ["/entrypoint.sh"]