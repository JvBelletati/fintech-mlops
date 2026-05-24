"""Treinamento de modelos com MLflow tracking + governanca + Model Card."""
from __future__ import annotations

import json
import random

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor
from src.governance.fairness import audit_multiple_attributes
from src.governance.gate import evaluate_gate
from src.governance.model_card import generate_model_card
from src.models.evaluate import compute_metrics
from src.utils.config import load_params, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_processed(params):
    target = params["preprocess"]["target_col"]
    train = pd.read_csv(resolve_path(params["paths"]["processed_train"]))
    test = pd.read_csv(resolve_path(params["paths"]["processed_test"]))
    a_train = pd.read_csv(resolve_path(params["paths"]["sensitive_train"]))
    a_test = pd.read_csv(resolve_path(params["paths"]["sensitive_test"]))
    X_train = train.drop(columns=[target])
    y_train = train[target]
    X_test = test.drop(columns=[target])
    y_test = test[target]
    logger.info(f"Treino: {X_train.shape} | Teste: {X_test.shape} | A_test: {a_test.shape}")
    return X_train, X_test, y_train, y_test, a_train, a_test


def build_estimator(model_type, model_params, seed):
    if model_type == "LogisticRegression":
        return LogisticRegression(**model_params, random_state=seed)
    if model_type == "RandomForestClassifier":
        return RandomForestClassifier(**model_params, random_state=seed)
    raise ValueError(f"Tipo de modelo nao suportado: {model_type}")


def build_pipeline(estimator, params):
    pp = params["preprocess"]
    preprocessor = build_preprocessor(
        numeric_features=pp["numeric_features"],
        categorical_features=pp["categorical_features"],
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])


def train_one_model(model_name, model_cfg, X_train, X_test, y_train, y_test, A_test, params):
    logger.info(f"=== Treinando: {model_name} ({model_cfg['type']}) ===")
    estimator = build_estimator(model_cfg["type"], model_cfg["params"], params["seed"])
    pipeline = build_pipeline(estimator, params)

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.set_tag("model_family", model_cfg["type"])
        mlflow.set_tag("seed", params["seed"])
        mlflow.log_params(model_cfg["params"])
        mlflow.log_param("model_type", model_cfg["type"])
        mlflow.log_param("seed", params["seed"])
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("n_test", len(X_test))

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test.values, y_pred, y_proba)
        mlflow.log_metrics(metrics)

        logger.info(f"Auditando fairness: {params['fairness']['audit_attributes']}")
        fairness_results = audit_multiple_attributes(
            y_true=y_test.values,
            y_pred=y_pred,
            sensitive_df=A_test,
            attributes_to_audit=params["fairness"]["audit_attributes"],
            min_group_size=params["fairness"]["min_group_size"],
        )

        for attr, audit in fairness_results.items():
            mlflow.log_metric(f"fairness_{attr}_dp_diff", audit["demographic_parity_difference"])
            mlflow.log_metric(f"fairness_{attr}_eo_diff", audit["equalized_odds_difference"])
            mlflow.log_metric(f"fairness_{attr}_fnr_disp", audit["false_negative_rate_disparity"])
            mlflow.log_metric(f"fairness_{attr}_fpr_disp", audit["false_positive_rate_disparity"])

        gate_result = evaluate_gate(
            metrics=metrics,
            fairness_results=fairness_results,
            acceptance=params["acceptance"],
            fairness_thresholds=params["fairness"]["thresholds"],
        )
        mlflow.set_tag("gate_passed", str(gate_result["passed"]))
        mlflow.log_dict(gate_result, "gate_result.json")
        mlflow.log_dict(fairness_results, "fairness_audit.json")

        card_path = resolve_path(params["paths"]["reports_dir"]) / f"model_card_{model_name}.md"
        generate_model_card(
            model_name=model_name,
            model_type=model_cfg["type"],
            model_params=model_cfg["params"],
            metrics=metrics,
            fairness_results=fairness_results,
            gate_result=gate_result,
            train_size=len(X_train),
            test_size=len(X_test),
            output_path=card_path,
            target_col=params["preprocess"]["target_col"],
            sensitive_attributes=params["preprocess"]["sensitive_features"],
        )
        mlflow.log_artifact(str(card_path), artifact_path="model_card")

        signature = infer_signature(X_train, pipeline.predict_proba(X_train))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(3),
        )
        mlflow.log_dict(params, "params_used.yaml")

        if gate_result["passed"]:
            model_uri = f"runs:/{run.info.run_id}/model"
            registered_name = params["mlflow"]["registered_model_name"]
            mv = mlflow.register_model(model_uri=model_uri, name=registered_name)
            logger.info(f"OK {model_name} registrado como '{registered_name}' v{mv.version}")
            client = mlflow.tracking.MlflowClient()
            client.set_registered_model_alias(name=registered_name, alias="staging", version=mv.version)
        else:
            logger.warning(f"BLOQUEADO {model_name} reprovado pelo gate. Nao registrado.")

        logger.info(f"{model_name} | run={run.info.run_id[:8]} | AUC={metrics['roc_auc']:.4f} | gate={gate_result['passed']}")

    return {
        "metrics": metrics,
        "fairness": fairness_results,
        "gate": gate_result,
        "model_card_path": str(card_path),
        "run_id": run.info.run_id,
    }


def run():
    params = load_params()
    set_seeds(params["seed"])
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    X_train, X_test, y_train, y_test, A_train, A_test = load_processed(params)

    all_results = {}
    for model_name, model_cfg in params["models"].items():
        all_results[model_name] = train_one_model(
            model_name, model_cfg, X_train, X_test, y_train, y_test, A_test, params,
        )

    logger.info("=" * 70)
    logger.info("RESUMO FINAL")
    logger.info("=" * 70)
    for name, res in all_results.items():
        m = res["metrics"]
        g = res["gate"]
        status = "APROVADO" if g["passed"] else "REJEITADO"
        logger.info(f"{name:25} | AUC={m['roc_auc']:.4f} | F1={m['f1']:.4f} | gate={status}")
    logger.info("=" * 70)

    summary_path = resolve_path(params["paths"]["reports_dir"]) / "training_summary.json"
    summary = {
        name: {
            "metrics": res["metrics"],
            "gate_passed": res["gate"]["passed"],
            "run_id": res["run_id"],
            "model_card": res["model_card_path"],
        }
        for name, res in all_results.items()
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Resumo salvo em {summary_path}")

    if not any(res["gate"]["passed"] for res in all_results.values()):
        raise SystemExit("Nenhum modelo passou no gate. Falhando o pipeline.")


if __name__ == "__main__":
    run()
