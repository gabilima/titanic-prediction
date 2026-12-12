# ---- base: application code and runtime dependencies ----
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY app ./app
RUN pip install .

# ---- trainer: download the data and train the model at build time ----
FROM base AS trainer
COPY scripts ./scripts
RUN python scripts/download_data.py --output data/raw/train.csv \
    && python -m app.ml.train --data data/raw/train.csv --output artifacts

# ---- runtime: only the installed package and the trained artifact ----
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/artifacts
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=base /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=base /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY --from=trainer /app/artifacts ./artifacts
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"
# One worker per container: scale with replicas. It also keeps Prometheus metrics
# consistent, since each process would otherwise keep its own counters.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
