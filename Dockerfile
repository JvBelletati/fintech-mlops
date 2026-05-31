# =============================================================================
# Dockerfile - Fintech Churn API
#
# Multi-stage build:
#   1) builder: instala dependencias (precisa de gcc para compilar wheels).
#   2) runtime: imagem slim final, copia so o necessario.
#
# Resultado tipico: ~400 MB (vs ~1.2 GB sem multi-stage).
# =============================================================================

# -----------------------------------------------------------------------------
# Estagio 1: builder
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Copia so o requirements primeiro para aproveitar cache do Docker:
# se requirements nao mudou, este layer e reusado.
COPY requirements.txt .

# Cria um venv isolado dentro de /opt/venv. Vai ser copiado pro runtime.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# -----------------------------------------------------------------------------
# Estagio 2: runtime
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Usuario non-root para seguranca (nunca rode container como root em prod).
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Copia o venv pronto do builder.
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# Copia somente o codigo necessario para servir a API.
# (.dockerignore exclui mlruns/, data/, tests/, etc.)
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser params.yaml ./
COPY --chown=appuser:appuser docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Garante que o entrypoint e executavel e a pasta mlruns existe.
RUN chmod +x /usr/local/bin/docker-entrypoint.sh && \
    mkdir -p /app/mlruns && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Healthcheck: o orquestrador (Docker Compose, K8s) chama /health.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

# Entrypoint normaliza os paths do mlruns antes de iniciar a API.
ENTRYPOINT ["docker-entrypoint.sh"]

# 1 worker no contexto de CPU-bound ML e suficiente.
# Em producao com mais throughput, considere gunicorn com uvicorn workers.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
