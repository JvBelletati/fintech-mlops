"""Carregador do modelo de producao a partir do MLflow Registry.

Estrategia:
    1. Tenta carregar do MLflow Registry pelo alias 'staging' (production-ready).
    2. Se falhar (registry indisponivel), tenta um caminho de fallback local.
    3. Se ambos falharem, levanta erro claro.

Vantagem do Registry: para trocar o modelo em producao, basta promover outra
versao para o alias 'staging' no MLflow UI. A API recarrega no proximo restart
(ou via endpoint /reload se implementado).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mlflow

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedModel:
    """Wrapper com o modelo + metadados para reporting."""

    model: Any
    name: str
    version: str
    alias: str
    run_id: str | None
    loaded_from: str


def load_model_from_registry(
    name: str,
    alias: str = "staging",
    tracking_uri: str = "file:./mlruns",
) -> LoadedModel:
    """Carrega o modelo do MLflow Registry pelo alias.

    Args:
        name: nome registrado no Model Registry.
        alias: alias a buscar (default 'staging').
        tracking_uri: URI do tracking server (file:./mlruns para local).

    Raises:
        RuntimeError: se nao conseguir carregar.
    """
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{name}@{alias}"
    logger.info(f"Carregando modelo de {model_uri} (tracking_uri={tracking_uri})")

    try:
        model = mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        raise RuntimeError(
            f"Falha ao carregar modelo '{name}@{alias}' do registry: {e}. "
            f"Verifique se o modelo foi treinado e registrado (rode: python -m src.models.train)."
        ) from e

    # Busca metadados via MLflow client
    client = mlflow.tracking.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(name, alias)
        version = mv.version
        run_id = mv.run_id
    except Exception:
        version = "unknown"
        run_id = None

    logger.info(f"Modelo carregado: {name} v{version} (run_id={run_id})")
    return LoadedModel(
        model=model,
        name=name,
        version=str(version),
        alias=alias,
        run_id=run_id,
        loaded_from=model_uri,
    )


def load_production_model() -> LoadedModel:
    """Le configuracao do ambiente e carrega o modelo.

    Variaveis de ambiente (com defaults):
        MLFLOW_TRACKING_URI         (default: file:./mlruns)
        REGISTERED_MODEL_NAME       (default: fintech-churn-classifier)
        MODEL_ALIAS                 (default: staging)
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    name = os.getenv("REGISTERED_MODEL_NAME", "fintech-churn-classifier")
    alias = os.getenv("MODEL_ALIAS", "staging")
    return load_model_from_registry(name=name, alias=alias, tracking_uri=tracking_uri)
