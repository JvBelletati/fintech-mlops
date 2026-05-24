"""Testes para src/governance/gate.py — o gate de aceitação."""
from __future__ import annotations

import pytest

from src.governance.gate import evaluate_gate


@pytest.fixture
def acceptance():
    return {"metric": "roc_auc", "min_value": 0.70}


@pytest.fixture
def fairness_thresholds():
    return {
        "demographic_parity_difference": 0.10,
        "equalized_odds_difference": 0.10,
        "false_negative_rate_disparity": 0.10,
    }


@pytest.fixture
def good_fairness():
    """Resultado de auditoria com disparidades baixas (passa no gate)."""
    return {
        "Sexo": {
            "demographic_parity_difference": 0.02,
            "equalized_odds_difference": 0.03,
            "false_negative_rate_disparity": 0.04,
            "false_positive_rate_disparity": 0.02,
        }
    }


@pytest.fixture
def bad_fairness():
    """Resultado com disparidade alta em DPD (falha no gate)."""
    return {
        "Sexo": {
            "demographic_parity_difference": 0.25,  # acima do threshold de 0.10
            "equalized_odds_difference": 0.05,
            "false_negative_rate_disparity": 0.05,
            "false_positive_rate_disparity": 0.05,
        }
    }


class TestGate:
    def test_passes_when_all_ok(self, acceptance, fairness_thresholds, good_fairness):
        metrics = {"roc_auc": 0.85}
        result = evaluate_gate(metrics, good_fairness, acceptance, fairness_thresholds)
        assert result["passed"] is True
        assert all(c["passed"] for c in result["checks"])

    def test_fails_on_low_performance(self, acceptance, fairness_thresholds, good_fairness):
        metrics = {"roc_auc": 0.50}  # abaixo do mínimo
        result = evaluate_gate(metrics, good_fairness, acceptance, fairness_thresholds)
        assert result["passed"] is False
        failed_names = [c["name"] for c in result["checks"] if not c["passed"]]
        assert "performance.roc_auc" in failed_names

    def test_fails_on_fairness_disparity(self, acceptance, fairness_thresholds, bad_fairness):
        metrics = {"roc_auc": 0.85}
        result = evaluate_gate(metrics, bad_fairness, acceptance, fairness_thresholds)
        assert result["passed"] is False
        failed = [c["name"] for c in result["checks"] if not c["passed"]]
        assert any("demographic_parity" in name for name in failed)

    def test_reports_all_checks(self, acceptance, fairness_thresholds, good_fairness):
        """O gate deve listar todos os checks, mesmo os que passaram."""
        metrics = {"roc_auc": 0.85}
        result = evaluate_gate(metrics, good_fairness, acceptance, fairness_thresholds)
        # 1 perf + 3 fairness = 4 checks (1 atributo * 3 thresholds)
        assert len(result["checks"]) == 4

    def test_multiple_attributes(self, acceptance, fairness_thresholds):
        """Com dois atributos, devemos ter 1 perf + 2*3 fairness = 7 checks."""
        metrics = {"roc_auc": 0.85}
        fairness = {
            "Sexo": {
                "demographic_parity_difference": 0.02,
                "equalized_odds_difference": 0.03,
                "false_negative_rate_disparity": 0.04,
                "false_positive_rate_disparity": 0.02,
            },
            "UF": {
                "demographic_parity_difference": 0.05,
                "equalized_odds_difference": 0.06,
                "false_negative_rate_disparity": 0.07,
                "false_positive_rate_disparity": 0.04,
            },
        }
        result = evaluate_gate(metrics, fairness, acceptance, fairness_thresholds)
        assert len(result["checks"]) == 7
        assert result["passed"] is True

    def test_unknown_performance_metric_raises(self, fairness_thresholds, good_fairness):
        metrics = {"accuracy": 0.85}  # sem 'roc_auc'
        acceptance = {"metric": "roc_auc", "min_value": 0.70}
        with pytest.raises(ValueError, match="roc_auc"):
            evaluate_gate(metrics, good_fairness, acceptance, fairness_thresholds)
