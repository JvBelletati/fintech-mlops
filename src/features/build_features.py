"""Construção do pipeline de features (ColumnTransformer).

Este módulo expõe UMA função: build_preprocessor(). Ela retorna um
ColumnTransformer que sabe:
- imputar valores nulos
- normalizar features numéricas (StandardScaler)
- one-hot encodar features categóricas

Por que ColumnTransformer em vez de transformar à mão?
    - Aplica transformações certas em colunas certas.
    - Encaixa dentro do Pipeline sklearn, evitando data leakage.
    - É serializável junto com o modelo (vira UM artefato MLflow).

Importante: o ColumnTransformer NÃO é treinado aqui — só é definido.
            O .fit() acontece dentro do Pipeline durante o treino.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Cria o ColumnTransformer para o pipeline.

    Args:
        numeric_features: nomes das colunas numéricas.
        categorical_features: nomes das colunas categóricas.

    Returns:
        ColumnTransformer pronto para entrar num Pipeline.
    """
    # Pipeline para colunas numéricas:
    #   1. Imputa nulos com a mediana (robusta a outliers)
    #   2. Normaliza (média 0, desvio 1) — necessário para LogisticRegression
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Pipeline para colunas categóricas:
    #   1. Imputa nulos com a categoria mais frequente
    #   2. One-Hot Encoding (handle_unknown="ignore" para não quebrar em produção
    #      se aparecer uma categoria nova nunca vista no treino)
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",        # qualquer coluna extra é descartada
        verbose_feature_names_out=False,
    )

    return preprocessor
