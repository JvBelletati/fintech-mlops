"""Métricas e avaliação de modelo.

Mantemos a avaliação separada do treino para:
- Reaproveitar em testes e em CI/CD (gate de aceitação).
- Facilitar comparação entre modelos no MLflow UI.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Calcula um conjunto padronizado de métricas para classificação binária.

    Args:
        y_true: rótulos verdadeiros (0/1).
        y_pred: rótulos preditos (0/1).
        y_proba: probabilidades da classe positiva (para ROC-AUC).

    Returns:
        dict com as métricas.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def passes_acceptance(metrics: dict[str, float], acceptance: dict[str, Any]) -> bool:
    """Verifica se o modelo passa no critério mínimo de aceitação.

    Usado pela Fase 4 (CI/CD) para bloquear o deploy de modelos ruins.
    """
    metric_name = acceptance["metric"]
    min_value = acceptance["min_value"]
    actual = metrics.get(metric_name)
    if actual is None:
        raise ValueError(f"Métrica '{metric_name}' não encontrada em {list(metrics)}")
    return actual >= min_value
