"""Auditoria de fairness usando Fairlearn.

Conceitos-chave:

- **Demographic Parity (DP)**: taxa de predicoes positivas deve ser igual entre grupos.
- **Equalized Odds (EO)**: TPR e FPR devem ser iguais entre grupos.
- **False Negative Rate (FNR)**: P(y_hat=0 | y=1). Caro em churn.

IMPORTANTE: atributos com muitas categorias (alta cardinalidade, ex: UF com 27 estados)
amplificam ruido amostral. Grupos com poucas observacoes podem dar disparidade alta
SO POR ACASO. Por isso filtramos grupos pequenos via min_group_size.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import accuracy_score, precision_score, recall_score


def _safe_precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)


def _safe_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)


def _filter_small_groups(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: pd.Series,
    min_group_size: int,
) -> tuple[np.ndarray, np.ndarray, pd.Series, dict[str, int]]:
    """Remove observacoes pertencentes a grupos menores que min_group_size.

    Retorna os arrays filtrados e um dict com os grupos removidos (para reporting).
    """
    counts = sensitive_feature.value_counts()
    small = counts[counts < min_group_size]
    if len(small) == 0:
        return y_true, y_pred, sensitive_feature, {}

    keep_mask = ~sensitive_feature.isin(small.index)
    return (
        y_true[keep_mask.values],
        y_pred[keep_mask.values],
        sensitive_feature[keep_mask.values].reset_index(drop=True),
        small.to_dict(),
    )


def audit_by_attribute(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: pd.Series,
    attribute_name: str,
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Audita o modelo em relacao a UM atributo sensivel.

    Args:
        y_true: rotulos verdadeiros (0/1).
        y_pred: predicoes (0/1).
        sensitive_feature: serie com o atributo sensivel.
        attribute_name: nome para reporting.
        min_group_size: grupos com menos observacoes que isso sao IGNORADOS
            para evitar ruido amostral. Default 30 e o minimo classico para
            inferencia confiavel.
    """
    # Filtra grupos pequenos para evitar ruido amostral.
    y_true_f, y_pred_f, sensitive_f, dropped_groups = _filter_small_groups(
        y_true, y_pred, sensitive_feature, min_group_size
    )

    metrics = {
        "accuracy": accuracy_score,
        "precision": _safe_precision,
        "recall": _safe_recall,
        "selection_rate": selection_rate,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
    }
    frame = MetricFrame(
        metrics=metrics,
        y_true=y_true_f,
        y_pred=y_pred_f,
        sensitive_features=sensitive_f,
    )

    dp_diff = float(demographic_parity_difference(
        y_true=y_true_f, y_pred=y_pred_f, sensitive_features=sensitive_f
    ))
    eo_diff = float(equalized_odds_difference(
        y_true=y_true_f, y_pred=y_pred_f, sensitive_features=sensitive_f
    ))

    by_group = frame.by_group
    fpr_disparity = float(by_group["false_positive_rate"].max() - by_group["false_positive_rate"].min())
    fnr_disparity = float(by_group["false_negative_rate"].max() - by_group["false_negative_rate"].min())

    return {
        "attribute": attribute_name,
        "n_groups_audited": int(sensitive_f.nunique()),
        "n_groups_dropped": len(dropped_groups),
        "dropped_groups": dropped_groups,  # grupos ignorados por serem pequenos
        "min_group_size": min_group_size,
        "groups": sensitive_f.value_counts().to_dict(),
        "overall": frame.overall.to_dict(),
        "by_group": by_group.to_dict(),
        "demographic_parity_difference": dp_diff,
        "equalized_odds_difference": eo_diff,
        "false_positive_rate_disparity": fpr_disparity,
        "false_negative_rate_disparity": fnr_disparity,
    }


def audit_multiple_attributes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_df: pd.DataFrame,
    attributes_to_audit: list[str],
    min_group_size: int = 30,
) -> dict[str, dict[str, Any]]:
    """Roda audit_by_attribute para cada atributo solicitado."""
    results = {}
    for attr in attributes_to_audit:
        if attr not in sensitive_df.columns:
            raise ValueError(f"Atributo '{attr}' nao esta em sensitive_df.")
        results[attr] = audit_by_attribute(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_feature=sensitive_df[attr].reset_index(drop=True),
            attribute_name=attr,
            min_group_size=min_group_size,
        )
    return results
