"""Download do dataset bruto do desafio.

Por que existe este script?
    - Em ambiente local, usamos DVC para versionar os dados.
    - No CI (GitHub Actions), nao temos o storage local do DVC.
    - Para o CI rodar sozinho, precisamos baixar o dataset de algum lugar publico.

Estrategia:
    1. Se o CSV ja existe localmente, nao faz nada (idempotente).
    2. Caso contrario, baixa do repositorio original do desafio.

Uso:
    python scripts/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# URL "raw" do CSV no repositorio original do desafio.
DATA_URL = (
    "https://raw.githubusercontent.com/lfbraz/"
    "introducao-ciclo-de-vida-de-modelos/main/data/dados_clientes.csv"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_PATH = PROJECT_ROOT / "data" / "raw" / "dados_clientes.csv"


def download() -> int:
    """Baixa o CSV se ainda nao existe. Retorna exit code (0 = sucesso)."""
    if TARGET_PATH.exists():
        size_kb = TARGET_PATH.stat().st_size / 1024
        print(f"[skip] {TARGET_PATH} ja existe ({size_kb:.0f} KB).")
        return 0

    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {DATA_URL}")
    print(f"           -> {TARGET_PATH}")

    try:
        urllib.request.urlretrieve(DATA_URL, TARGET_PATH)
    except Exception as e:
        print(f"[error] Falha no download: {e}", file=sys.stderr)
        return 1

    size_kb = TARGET_PATH.stat().st_size / 1024
    print(f"[ok] Baixado com sucesso ({size_kb:.0f} KB).")
    return 0


if __name__ == "__main__":
    sys.exit(download())
