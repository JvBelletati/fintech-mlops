"""Pré-processamento dos dados brutos.

Fluxo:
    1) Carregar o CSV bruto.
    2) Tratar nulos (drop em linhas sem target; imputar nas features).
    3) Separar X (features que vão pro modelo), y (target), A (atributos sensíveis).
    4) Fazer train/test split estratificado.
    5) Salvar tudo em data/processed/.

Por que separar A (sensíveis) em outro arquivo?
    - A NÃO entra no modelo (para não discriminar diretamente).
    - A é usado na Fase 3 (Fairlearn) para auditar o modelo treinado.
    - Manter alinhamento por índice entre X_test, y_test e A_test é crítico.

Como rodar (da raiz do projeto):
    python -m src.data.preprocess
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_params, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: str) -> pd.DataFrame:
    """Carrega o CSV bruto. Detecta BOM (UTF-8 BOM) automaticamente."""
    full_path = resolve_path(path)
    logger.info(f"Carregando dados brutos de {full_path}")
    # encoding='utf-8-sig' remove o BOM (﻿) que aparece no início de alguns CSVs.
    df = pd.read_csv(full_path, encoding="utf-8-sig")
    logger.info(f"Dados carregados: {df.shape[0]} linhas, {df.shape[1]} colunas")
    return df


def clean_data(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Limpeza básica:
    - Remove linhas sem target (não podemos treinar com target nulo).
    - Garante que o target é inteiro (0/1).

    NÃO faz imputação de features aqui — isso fica no Pipeline sklearn
    para evitar data leakage entre treino e teste.
    """
    initial_rows = len(df)

    # 1. Drop linhas sem target
    df = df.dropna(subset=[target_col]).copy()
    dropped = initial_rows - len(df)
    if dropped > 0:
        logger.warning(f"Removidas {dropped} linhas com {target_col} nulo")

    # 2. Garante tipo correto do target
    df[target_col] = df[target_col].astype(int)

    return df


def split_columns(
    df: pd.DataFrame,
    target_col: str,
    drop_pii: list[str],
    sensitive_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Separa o DataFrame em:
    - X: features que vão pro modelo (numéricas + categóricas, sem PII e sem sensíveis)
    - y: target
    - A: atributos sensíveis (mantidos para auditoria de fairness)

    Validamos que todas as colunas esperadas existem — falhar cedo é melhor
    que descobrir um erro só depois do treino.
    """
    expected = set(numeric_features + categorical_features + sensitive_features + [target_col])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Colunas esperadas não encontradas no CSV: {missing}")

    feature_cols = numeric_features + categorical_features
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    A = df[sensitive_features].copy()

    logger.info(f"X: {X.shape} | y: {y.shape} (positivos: {y.sum()}) | A: {A.shape}")
    logger.info(f"Colunas dropadas (PII): {drop_pii}")
    return X, y, A


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    A: pd.DataFrame,
    test_size: float,
    stratify: bool,
    seed: int,
) -> tuple:
    """Train/test split mantendo alinhamento de índices entre X, y e A.

    stratify=True garante que a proporção do target é a mesma em treino e teste
    (importante quando o target é desbalanceado).
    """
    stratify_arr = y if stratify else None
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A,
        test_size=test_size,
        stratify=stratify_arr,
        random_state=seed,
    )
    logger.info(
        f"Split: train={len(X_train)} ({y_train.mean():.2%} pos) | "
        f"test={len(X_test)} ({y_test.mean():.2%} pos)"
    )
    return X_train, X_test, y_train, y_test, A_train, A_test


def save_processed(
    X_train, X_test, y_train, y_test, A_train, A_test, params: dict
) -> None:
    """Salva os arquivos processados. Concatenamos X+y para facilitar leitura."""
    processed_dir = resolve_path(params["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    train = X_train.copy()
    train[params["preprocess"]["target_col"]] = y_train.values
    test = X_test.copy()
    test[params["preprocess"]["target_col"]] = y_test.values

    train.to_csv(resolve_path(params["paths"]["processed_train"]), index=False)
    test.to_csv(resolve_path(params["paths"]["processed_test"]), index=False)
    A_train.to_csv(resolve_path(params["paths"]["sensitive_train"]), index=False)
    A_test.to_csv(resolve_path(params["paths"]["sensitive_test"]), index=False)

    logger.info(f"Dados processados salvos em {processed_dir}")


def run() -> None:
    """Orquestra o pipeline de pré-processamento."""
    params = load_params()
    pp = params["preprocess"]

    df = load_raw_data(params["paths"]["raw_data"])
    df = clean_data(df, target_col=pp["target_col"])
    X, y, A = split_columns(
        df,
        target_col=pp["target_col"],
        drop_pii=pp["drop_pii"],
        sensitive_features=pp["sensitive_features"],
        numeric_features=pp["numeric_features"],
        categorical_features=pp["categorical_features"],
    )
    X_train, X_test, y_train, y_test, A_train, A_test = split_train_test(
        X, y, A,
        test_size=params["split"]["test_size"],
        stratify=params["split"]["stratify"],
        seed=params["seed"],
    )
    save_processed(X_train, X_test, y_train, y_test, A_train, A_test, params)
    logger.info("Pré-processamento concluído com sucesso ✔")


if __name__ == "__main__":
    run()
