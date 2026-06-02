"""Testes para src/monitoring/drift.py e alert.py"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.alert import clear_flag, write_flag
from src.monitoring.drift import detect_drift


@pytest.fixture
def reference_df():
    """Dados de treino simulados."""
    np.random.seed(42)
    return pd.DataFrame({
        "Idade": np.random.normal(40, 10, 500).clip(18, 80),
        "RendaMensal": np.random.normal(5000, 1500, 500).clip(0, None),
        "CanalPref": np.random.choice(["Push", "Email", "SMS"], 500, p=[0.5, 0.3, 0.2]),
    })


class TestDetectDrift:
    def test_no_drift_when_same_distribution(self, reference_df):
        """Se current == reference, nao deve detectar drift."""
        current = reference_df.copy()
        report = detect_drift(
            reference=reference_df,
            current=current,
            numeric_features=["Idade", "RendaMensal"],
            categorical_features=["CanalPref"],
        )
        assert report.has_drift is False
        assert report.n_drifted == 0
        assert report.n_features == 3

    def test_detects_drift_in_numeric(self, reference_df):
        """Renda divide por 3 -> distribuicao muda drasticamente."""
        current = reference_df.copy()
        current["RendaMensal"] = current["RendaMensal"] / 3
        report = detect_drift(
            reference=reference_df,
            current=current,
            numeric_features=["Idade", "RendaMensal"],
            categorical_features=["CanalPref"],
        )
        assert report.has_drift is True
        drifted_names = [f.feature for f in report.by_feature if f.drifted]
        assert "RendaMensal" in drifted_names
        # Idade nao mudou -> nao deve estar drifted
        assert "Idade" not in drifted_names

    def test_detects_drift_in_categorical(self, reference_df):
        """Canal muda completamente -> chi-square detecta."""
        current = reference_df.copy()
        current["CanalPref"] = "Ligacao"  # categoria nova!
        report = detect_drift(
            reference=reference_df,
            current=current,
            numeric_features=["Idade", "RendaMensal"],
            categorical_features=["CanalPref"],
        )
        drifted_names = [f.feature for f in report.by_feature if f.drifted]
        assert "CanalPref" in drifted_names

    def test_to_dict_serializable(self, reference_df):
        """O relatorio deve ser JSON-serializavel."""
        current = reference_df.copy()
        report = detect_drift(
            reference=reference_df,
            current=current,
            numeric_features=["Idade"],
            categorical_features=["CanalPref"],
        )
        d = report.to_dict()
        # Nao deve quebrar
        json.dumps(d)
        assert "by_feature" in d
        assert "drift_share" in d

    def test_handles_missing_columns(self, reference_df):
        """Colunas que nao existem devem ser puladas sem quebrar."""
        report = detect_drift(
            reference=reference_df,
            current=reference_df,
            numeric_features=["Idade", "InexistenteX"],
            categorical_features=["CanalPref"],
        )
        # Inexistente pulada -> 2 features analisadas em vez de 3
        assert report.n_features == 2


class TestAlert:
    def test_write_flag_creates_file(self, tmp_path):
        flag = tmp_path / "DRIFT.flag"
        write_flag(flag, {"has_drift": True, "n_drifted": 2})
        assert flag.exists()
        content = json.loads(flag.read_text(encoding="utf-8"))
        assert "detected_at" in content
        assert content["report"]["has_drift"] is True

    def test_clear_flag_removes_file(self, tmp_path):
        flag = tmp_path / "DRIFT.flag"
        flag.write_text("{}")
        assert clear_flag(flag) is True
        assert not flag.exists()

    def test_clear_flag_no_op_when_missing(self, tmp_path):
        flag = tmp_path / "nao_existe.flag"
        assert clear_flag(flag) is False
