"""Deteccao de data drift entre treino (referencia) e producao (atual).

Metricas:
- Kolmogorov-Smirnov test para features NUMERICAS
  H0: as duas amostras vem da mesma distribuicao.
  Se p < alpha (ex: 0.05), REJEITA H0 -> ha drift.
- Chi-square test para features CATEGORICAS
  Compara frequencias observadas vs esperadas.

Decisoes:
- Threshold padrao: alpha=0.05 (mesmo do scipy.stats.ks_2samp).
- Para evitar falsos positivos com testes multiplos, podemos aplicar
  correcao de Bonferroni (alpha / n_features). Por padrao, NAO aplicamos
  para manter sensibilidade alta - facil de mudar via parametro.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class FeatureDriftResult:
    feature: str
    feature_type: str  # "numeric" | "categorical"
    statistic: float
    p_value: float
    drifted: bool
    method: str  # "ks" | "chi2"


@dataclass
class DriftReport:
    n_features: int
    n_drifted: int
    alpha: float
    by_feature: list[FeatureDriftResult] = field(default_factory=list)

    @property
    def drift_share(self) -> float:
        return self.n_drifted / self.n_features if self.n_features else 0.0

    @property
    def has_drift(self) -> bool:
        """Considera que ha drift se >= 1 feature drift-detectada."""
        return self.n_drifted > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_features": self.n_features,
            "n_drifted": self.n_drifted,
            "drift_share": self.drift_share,
            "has_drift": self.has_drift,
            "alpha": self.alpha,
            "by_feature": [
                {
                    "feature": f.feature,
                    "type": f.feature_type,
                    "statistic": f.statistic,
                    "p_value": f.p_value,
                    "drifted": f.drifted,
                    "method": f.method,
                }
                for f in self.by_feature
            ],
        }


def _ks_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """KS test entre duas amostras. Retorna (statistic, p_value)."""
    result = stats.ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


def _chi2_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Chi-square entre frequencias de duas series categoricas.

    Alinha as categorias (uniao) e usa frequencias observadas vs esperadas.
    """
    # Une todas as categorias para alinhamento
    cats = sorted(set(reference.dropna().astype(str)) | set(current.dropna().astype(str)))
    ref_counts = reference.astype(str).value_counts().reindex(cats, fill_value=0)
    cur_counts = current.astype(str).value_counts().reindex(cats, fill_value=0)

    # Evita zeros (chi2 precisa de freq esperada > 0)
    contingency = np.array([ref_counts.values, cur_counts.values]) + 1
    chi2, p_value, _, _ = stats.chi2_contingency(contingency)
    return float(chi2), float(p_value)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    alpha: float = 0.05,
) -> DriftReport:
    """Compara distribuicoes feature-a-feature entre referencia e atual.

    Args:
        reference: dados de treino (baseline).
        current: dados de producao (predicoes recentes).
        numeric_features: lista de colunas numericas.
        categorical_features: lista de colunas categoricas.
        alpha: nivel de significancia (default 0.05).
    """
    results: list[FeatureDriftResult] = []

    for feat in numeric_features:
        if feat not in reference.columns or feat not in current.columns:
            continue
        ref_vals = reference[feat].dropna().to_numpy()
        cur_vals = current[feat].dropna().to_numpy()
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue
        stat, p = _ks_test(ref_vals, cur_vals)
        results.append(FeatureDriftResult(
            feature=feat,
            feature_type="numeric",
            statistic=stat,
            p_value=p,
            drifted=p < alpha,
            method="ks",
        ))

    for feat in categorical_features:
        if feat not in reference.columns or feat not in current.columns:
            continue
        stat, p = _chi2_test(reference[feat], current[feat])
        results.append(FeatureDriftResult(
            feature=feat,
            feature_type="categorical",
            statistic=stat,
            p_value=p,
            drifted=p < alpha,
            method="chi2",
        ))

    n_drifted = sum(1 for r in results if r.drifted)
    return DriftReport(
        n_features=len(results),
        n_drifted=n_drifted,
        alpha=alpha,
        by_feature=results,
    )
