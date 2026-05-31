#!/bin/sh
# =============================================================================
# Entrypoint do container.
#
# Resolve um problema classico do MLflow com backend file://:
# os meta.yaml gravam o caminho absoluto onde foram criados.
# Aqui normalizamos para /app/mlruns ANTES de subir a API.
# =============================================================================
set -e

if [ -d "/app/mlruns" ]; then
    echo "[entrypoint] Normalizando paths em /app/mlruns para o container..."
    python /app/scripts/fix_mlruns_paths.py --target /app/mlruns || \
        echo "[entrypoint] WARN: fix_mlruns_paths falhou (provavelmente mlruns vazio)"
fi

# Executa o CMD definido no Dockerfile (ou os args passados).
exec "$@"
