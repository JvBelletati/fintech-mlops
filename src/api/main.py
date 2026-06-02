"""API FastAPI para servir o modelo de churn.

Endpoints:
    GET  /                  -> redirect para /docs
    GET  /health            -> healthcheck leve (sem inferencia)
    GET  /model/info        -> metadados do modelo carregado
    POST /predict           -> probabilidade de churn para 1 cliente
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from src.api.model_loader import LoadedModel, load_production_model
from src.api.schemas import ClienteInput, HealthResponse, ModelInfo, PredictionOutput
from src.monitoring.prediction_logger import PredictionLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)

PREDICTION_LOG_PATH = Path("logs/predictions.jsonl")

# Estado compartilhado: o modelo + o logger de predicoes.
state: dict[str, Any] = {"model": None, "prediction_logger": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Iniciando aplicacao - carregando modelo...")
    try:
        state["model"] = load_production_model()
        logger.info("Modelo carregado com sucesso.")
    except Exception as e:
        logger.error(f"Falha ao carregar modelo no startup: {e}")
        state["model"] = None

    state["prediction_logger"] = PredictionLogger(PREDICTION_LOG_PATH)
    logger.info(f"Prediction logger inicializado em {PREDICTION_LOG_PATH}")
    yield
    logger.info("Encerrando aplicacao.")


app = FastAPI(
    title="Fintech Churn Prediction API",
    description=(
        "API de predicao de churn para a FIAP Fintech.\n\n"
        "Modelo treinado com auditoria de fairness (Fairlearn) e gate de governanca. "
        "Predicoes sao logadas em `logs/predictions.jsonl` para deteccao de drift."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_loaded_model() -> LoadedModel:
    loaded = state.get("model")
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo nao esta carregado. Verifique os logs do startup.",
        )
    return loaded


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["infra"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if state.get("model") is not None else "degraded",
        model_loaded=state.get("model") is not None,
    )


@app.get("/model/info", response_model=ModelInfo, tags=["infra"])
async def model_info() -> ModelInfo:
    loaded = _get_loaded_model()
    return ModelInfo(
        name=loaded.name,
        version=loaded.version,
        alias=loaded.alias,
        run_id=loaded.run_id,
        loaded_from=loaded.loaded_from,
    )


@app.post("/predict", response_model=PredictionOutput, tags=["predicao"])
async def predict(
    cliente: ClienteInput,
    background_tasks: BackgroundTasks,
    threshold: float = Query(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Limiar para converter probabilidade em classe.",
    ),
) -> PredictionOutput:
    """Predicao de churn para um unico cliente."""
    loaded = _get_loaded_model()

    features = cliente.model_dump()
    df = pd.DataFrame([features])

    try:
        proba = float(loaded.model.predict_proba(df)[0][1])
    except Exception as e:
        logger.error(f"Erro durante inferencia: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na inferencia: {e}") from e

    prediction = int(proba >= threshold)

    # Log assincrono (nao bloqueia a resposta)
    pred_logger = state.get("prediction_logger")
    if pred_logger is not None:
        background_tasks.add_task(
            pred_logger.log_prediction,
            features=features,
            probability=proba,
            prediction=prediction,
            threshold=threshold,
            model_version=loaded.version,
        )

    return PredictionOutput(
        probability=proba,
        prediction=prediction,
        threshold_used=threshold,
        model_version=loaded.version,
    )
