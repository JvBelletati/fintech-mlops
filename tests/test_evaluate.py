"""Testes para src/models/evaluate.py"""
from __future__ import annotations

import numpy as np
import pytest

from src.models.evaluate import compute_metrics, passes_acceptance


@pytest.fixture
def perfect_predictions():
    """Caso ideal: modelo acerta tudo."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = y_true.copy()
    y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.05, 0.95])
    return y_true, y_pred, y_proba


@pytest.fixture
def random_predictions():
    """Caso ruim: modelo aleatório (AUC ~ 0.5)."""
    np.random.seed(0)
    y_true = np.random.randint(0, 2, size=100)
    y_pred = np.random.randint(0, 2, size=100)
    y_proba = np.random.rand(100)
    return y_true, y_pred, y_proba


class TestComputeMetrics:
    def test_perfect_classifier_has_all_ones(self, perfect_predictions):
        y_true, y_pred, y_proba = perfect_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        assert m["accuracy"] == 1.0
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["roc_auc"] == 1.0

    def test_returns_all_expected_keys(self, perfect_predictions):
        y_true, y_pred, y_proba = perfect_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        expected = {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert set(m.keys()) == expected

    def test_returns_floats(self, perfect_predictions):
        y_true, y_pred, y_proba = perfect_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        for v in m.values():
            assert isinstance(v, float)


class TestPassesAcceptance:
    def test_passes_when_above_threshold(self):
        metrics = {"roc_auc": 0.85}
        acceptance = {"metric": "roc_auc", "min_value": 0.70}
        assert passes_acceptance(metrics, acceptance) is True

    def test_fails_when_below_threshold(self):
        metrics = {"roc_auc": 0.60}
        acceptance = {"metric": "roc_auc", "min_value": 0.70}
        assert passes_acceptance(metrics, acceptance) is False

    def test_raises_on_unknown_metric(self):
        metrics = {"accuracy": 0.9}
        acceptance = {"metric": "roc_auc", "min_value": 0.70}
        with pytest.raises(ValueError, match="roc_auc"):
            passes_acceptance(metrics, acceptance)
