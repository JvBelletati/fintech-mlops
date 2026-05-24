"""Gate de governança: bloqueia modelos que falham em performance ou fairness.

A função `evaluate_gate` retorna um relatório com TODOS os checks (passa/falha)
e o veredicto final. Usado tanto no script de treino (para registrar ou não
no MLflow Registry) quanto no CI/CD (para bloquear merges).

Filosofia: falhar EXPLÍCITO e CEDO. Cada check tem uma razão clara.
"""
from __future__ import annotations

from typing import Any


def evaluate_gate(
    metrics: dict[str, float],
    fairness_results: dict[str, dict[str, Any]],
    acceptance: dict[str, Any],
    fairness_thresholds: dict[str, float],
) -> dict[str, Any]:
    """Avalia se o modelo passa em todos os critérios.

    Args:
        metrics: métricas globais do modelo (vindas de evaluate.compute_metrics).
        fairness_results: dict {atributo: {métricas de fairness}}.
        acceptance: critério de performance, ex: {"metric": "roc_auc", "min_value": 0.70}.
        fairness_thresholds: dict {nome do check: valor máx permitido}, ex:
            {"demographic_parity_difference": 0.10,
             "equalized_odds_difference": 0.10}

    Returns:
        {
            "passed": bool,
            "checks": [
                {"name": ..., "value": ..., "threshold": ..., "passed": bool, "reason": str},
                ...
            ]
        }
    """
    checks: list[dict[str, Any]] = []

    # --- Check 1: performance (já existia na Fase 2) ---
    perf_metric = acceptance["metric"]
    perf_min = acceptance["min_value"]
    perf_actual = metrics.get(perf_metric)
    if perf_actual is None:
        raise ValueError(f"Métrica '{perf_metric}' não encontrada.")
    perf_ok = perf_actual >= perf_min
    checks.append({
        "name": f"performance.{perf_metric}",
        "value": float(perf_actual),
        "threshold": float(perf_min),
        "passed": perf_ok,
        "reason": "ok" if perf_ok else f"{perf_metric}={perf_actual:.4f} < mínimo {perf_min}",
    })

    # --- Checks 2..N: fairness por atributo sensível ---
    for attribute, audit in fairness_results.items():
        for check_name, max_allowed in fairness_thresholds.items():
            actual = audit.get(check_name)
            if actual is None:
                continue  # checagem não aplicável a este atributo
            passed = actual <= max_allowed
            checks.append({
                "name": f"fairness.{attribute}.{check_name}",
                "value": float(actual),
                "threshold": float(max_allowed),
                "passed": passed,
                "reason": (
                    "ok" if passed
                    else f"{check_name}={actual:.4f} > máximo {max_allowed} (atributo: {attribute})"
                ),
            })

    overall_passed = all(c["passed"] for c in checks)

    return {
        "passed": overall_passed,
        "checks": checks,
        "summary": (
            "✅ Modelo APROVADO em todos os checks de governança."
            if overall_passed
            else f"❌ Modelo REJEITADO. Falhas: {[c['name'] for c in checks if not c['passed']]}"
        ),
    }
