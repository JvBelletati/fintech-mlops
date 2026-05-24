"""Logger compartilhado. Usar este em TODOS os módulos para padronizar."""
from __future__ import annotations

import logging
import sys


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Retorna um logger configurado com formato padronizado.

    Por que não usar print()?
    - logs têm níveis (INFO, WARNING, ERROR) — print() não tem.
    - logs podem ser desligados em produção sem editar o código.
    - logs vão pra stderr/arquivos/serviços (Datadog, etc.) facilmente.
    """
    logger = logging.getLogger(name)

    # Evita adicionar handlers duplicados se o logger já foi configurado.
    if logger.handlers:
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
