"""Carregador de configuração do params.yaml.

Encapsular o load num único lugar facilita:
- testar (mockar o arquivo numa fixture)
- mudar de YAML para outra fonte (env vars, banco) sem reescrever o resto
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Raiz do projeto = duas pastas acima deste arquivo (src/utils/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params(path: Path | str = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Carrega o params.yaml e retorna um dict.

    Args:
        path: caminho para o arquivo YAML. Default: params.yaml na raiz.

    Returns:
        dict com toda a configuração.

    Raises:
        FileNotFoundError: se o arquivo não existir.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de configuração não encontrado: {path}. "
            "Rode o script da raiz do projeto."
        )

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative: str) -> Path:
    """Converte um caminho relativo (do params.yaml) em absoluto."""
    return PROJECT_ROOT / relative
