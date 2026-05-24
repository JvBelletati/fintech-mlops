"""Testes unitários para src/data/preprocess.py

Por que testar isso?
- O desafio pede explicitamente testes de manipulação de nulos.
- Se algum dia o CSV mudar (coluna nova, encoding diferente), os testes pegam.
- Testes rodam em < 1s, dão segurança para mexer no código.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import clean_data, split_columns


# ---------------------------------------------------------------------------
# Fixtures: dados fake mínimos para os testes
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_df() -> pd.DataFrame:
    """DataFrame minúsculo simulando o schema do CSV real."""
    return pd.DataFrame({
        "CodigoCliente": [1, 2, 3, 4, 5],
        "PrimeiroNome": ["Ana", "Bruno", "Carla", "Diego", "Elena"],
        "Sexo": ["Feminino", "Masculino", "Feminino", "Masculino", "Feminino"],
        "UF": ["SP", "RJ", "MG", "SP", "RJ"],
        "Cidade": ["São Paulo", "Rio", "BH", "Campinas", "Niterói"],
        "UFCompleto": ["São Paulo", "Rio de Janeiro", "Minas Gerais", "São Paulo", "Rio de Janeiro"],
        "Pais": ["BR", "BR", "BR", "BR", "BR"],
        "PaisCompleto": ["Brazil"] * 5,
        "Idade": [30, 45, 28, 60, 35],
        "RendaMensal": [5000, 8000, 3000, 12000, 6000],
        "PercentualUtilizacaoLimite": [0.5, 0.9, 0.2, 0.7, 0.4],
        "QtdTransacoesNegadas": [1, 5, 0, 3, 2],
        "AnosDeRelacionamentoBanco": [2, 5, 1, 10, 3],
        "JaUsouChequeEspecial": [0, 1, 0, 1, 0],
        "QtdEmprestimos": [0, 2, 0, 1, 1],
        "NumeroAtendimentos": [3, 10, 1, 5, 4],
        "TMA": [5, 80, 2, 30, 15],
        "IndiceSatisfacao": [4, 2, 5, 3, 4],
        "Saldo": [10000, 5000, 20000, 1000, 8000],
        "CLTV": [50, 80, 30, 100, 60],
        "CanalPref": ["Push", "Email", "Push", "SMS", "Email"],
        "Churn": [0, 1, 0, 1, 0],
    })


@pytest.fixture
def base_config() -> dict:
    """Configuração mínima compatível com sample_df."""
    return {
        "target_col": "Churn",
        "drop_pii": ["CodigoCliente", "PrimeiroNome"],
        "sensitive_features": ["Sexo", "Cidade", "UF", "UFCompleto", "Pais", "PaisCompleto"],
        "numeric_features": [
            "Idade", "RendaMensal", "PercentualUtilizacaoLimite", "QtdTransacoesNegadas",
            "AnosDeRelacionamentoBanco", "JaUsouChequeEspecial", "QtdEmprestimos",
            "NumeroAtendimentos", "TMA", "IndiceSatisfacao", "Saldo", "CLTV",
        ],
        "categorical_features": ["CanalPref"],
    }


# ---------------------------------------------------------------------------
# Testes de clean_data
# ---------------------------------------------------------------------------
class TestCleanData:
    def test_remove_rows_with_null_target(self, sample_df):
        """Linhas com target nulo devem ser removidas."""
        df = sample_df.copy()
        df.loc[0, "Churn"] = np.nan
        df.loc[2, "Churn"] = np.nan

        result = clean_data(df, target_col="Churn")

        assert len(result) == 3
        assert result["Churn"].isnull().sum() == 0

    def test_keeps_nulls_in_features(self, sample_df):
        """Nulos em FEATURES não devem ser removidos — isso é trabalho do imputer."""
        df = sample_df.copy()
        df.loc[0, "RendaMensal"] = np.nan

        result = clean_data(df, target_col="Churn")

        assert len(result) == 5  # ninguém foi dropado
        assert result["RendaMensal"].isnull().sum() == 1

    def test_target_becomes_integer(self, sample_df):
        """Target deve ser int (alguns CSVs vêm como float)."""
        df = sample_df.copy()
        df["Churn"] = df["Churn"].astype(float)

        result = clean_data(df, target_col="Churn")

        assert result["Churn"].dtype == np.int64 or result["Churn"].dtype == np.int32

    def test_does_not_mutate_input(self, sample_df):
        """clean_data não deve modificar o DataFrame original."""
        original = sample_df.copy()
        _ = clean_data(sample_df, target_col="Churn")
        pd.testing.assert_frame_equal(sample_df, original)


# ---------------------------------------------------------------------------
# Testes de split_columns
# ---------------------------------------------------------------------------
class TestSplitColumns:
    def test_x_has_only_model_features(self, sample_df, base_config):
        """X deve conter SOMENTE numéricas + categóricas (não-sensíveis)."""
        X, _, _ = split_columns(sample_df, **base_config)
        expected_cols = base_config["numeric_features"] + base_config["categorical_features"]
        assert list(X.columns) == expected_cols

    def test_y_is_target(self, sample_df, base_config):
        """y deve ser apenas o target."""
        _, y, _ = split_columns(sample_df, **base_config)
        assert y.name == base_config["target_col"]
        assert len(y) == len(sample_df)

    def test_a_contains_sensitive_only(self, sample_df, base_config):
        """A deve conter SOMENTE as features sensíveis."""
        _, _, A = split_columns(sample_df, **base_config)
        assert list(A.columns) == base_config["sensitive_features"]

    def test_x_y_a_index_aligned(self, sample_df, base_config):
        """X, y e A precisam ter o MESMO índice — senão a auditoria de fairness quebra."""
        X, y, A = split_columns(sample_df, **base_config)
        assert (X.index == y.index).all()
        assert (X.index == A.index).all()

    def test_x_does_not_contain_sensitive(self, sample_df, base_config):
        """X jamais pode ter atributos sensíveis (regra de governança)."""
        X, _, _ = split_columns(sample_df, **base_config)
        for sensitive in base_config["sensitive_features"]:
            assert sensitive not in X.columns, (
                f"Atributo sensível '{sensitive}' vazou em X — viola governança!"
            )

    def test_raises_on_missing_column(self, sample_df, base_config):
        """Deve falhar cedo se faltar uma coluna esperada."""
        df_broken = sample_df.drop(columns=["Idade"])
        with pytest.raises(ValueError, match="Idade"):
            split_columns(df_broken, **base_config)
