# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS dependencies
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.docker.txt requirements.docker-constraints.txt requirements.docker-torch.txt ./
# Install only the pinned CPU wheels first. The second install resolves their dependencies.
RUN python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -r requirements.docker-torch.txt \
    && python -m pip install --index-url https://pypi.org/simple -r requirements.docker.txt -c requirements.docker-constraints.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None, 'GPU wheel prohibited'"

FROM python:3.12-slim-bookworm AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/supportiq/.cache/huggingface XDG_CACHE_HOME=/home/supportiq/.cache \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# libgomp is required for CPU numerical workloads; ca-certificates supports HTTPS.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 supportiq \
    && useradd --uid 10001 --gid 10001 --create-home supportiq \
    && mkdir -p /home/supportiq/.cache/huggingface /app/models /app/data /app/knowledge_base /app/docs \
    && chown -R 10001:10001 /home/supportiq
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY backend/ ./backend/
COPY scripts/init_database.py ./scripts/init_database.py
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
# Single worker retains the process-local rate and in-flight limits.
CMD ["python","-m","uvicorn","backend.api.main:app","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
