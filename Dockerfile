# RevoPrint API: FastAPI + SQLite, CPU only.
#   docker build -t revoprint-api .
#   docker run -p 8000:8000 -v revoprint-data:/data revoprint-api
# (docker compose up --build does both and reads settings from .env)
# Same official image is mirrored at public.ecr.aws/docker/library/python:3.11-slim
# if Docker Hub rate-limits you: docker build --build-arg BASE_IMAGE=... .
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REVOPRINT_DB=/data/revoprint.db \
    REVOPRINT_DEMO=0

LABEL org.opencontainers.image.source="https://github.com/Darsh-xye/revoprint" \
      org.opencontainers.image.description="RevoPrint: revocable fingerprint templates (FastAPI + SQLite)" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /srv

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Only what the service needs: model code, the demo checkpoints and the API.
COPY src/ src/
COPY app/demo_core.py app/
COPY checkpoints/demo/ checkpoints/demo/
COPY api/ api/

RUN useradd --create-home --uid 1000 revo && mkdir -p /data && chown revo /data
USER revo
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:%s/health' % __import__('os').environ['PORT'])" || exit 1

# Hosts like Render or Hugging Face Spaces pass the port in $PORT.
ENV PORT=8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --no-access-log --proxy-headers"]
