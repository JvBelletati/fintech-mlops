"""API FastAPI para servir o modelo de churn.

Endpoints:
    GET  /                  -> redirect para /docs
    GET  /health            -> healthcheck leve (sem inferencia)
    GET  /model/info        -> metadados do modelo carregado
    POST /predict           -> probabilidade de churn para 1 cliente

Como rodar local:
    uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

Documentacao interativa:
    http://localhost:8000/docs       (Swagger UI)
    http://localhost:8000/redoc      (ReDoc)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from src.api.model_loader import LoadedModel, load_production_model
from src.api.schemas import ClienteInput, HealthResponse, ModelInfo, PredictionOutput
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Estado compartilhado: o modelo carregado uma vez no startup.
state: dict[str, Any] = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown da aplicacao.

    `lifespan` e a forma moderna do FastAPI substituindo on_event('startup').
    Tudo antes do yield roda no startup; depois do yield, no shutdown.
    """
    logger.info("Iniciando aplicacao - carregando modelo...")
    try:
        state["model"] = load_production_model()
        logger.info("Modelo carregado com sucesso.")
    except Exception as e:
        logger.error(f"Falha ao carregar modelo no startup: {e}")
        # Nao bloqueia o startup: /health vai retornar 'degraded'
        # e /predict vai retornar 503.
        state["model"] = None
    yield
    logger.info("Encerrando aplicacao.")


app = FastAPI(
    title="Fintech Churn Prediction API",
    description=(
        "API de predicao de churn para a FIAP Fintech.\n\n"
        "Modelo treinado com auditoria de fairness (Fairlearn) e gate de governanca. "
        "Veja os Model Cards em `reports/` para detalhes sobre uso, limitacoes e "
        "metricas por grupo demografico."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_loaded_model() -> LoadedModel:
    """Retorna o modelo ou levanta 503 se nao carregou."""
    loaded = state.get("model")
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Modelo nao esta carregado. Verifique os logs do startup. "
                "Possiveis causas: modelo nao registrado no MLflow Registry "
                "ou MLFLOW_TRACKING_URI configurado errado."
            ),
        )
    return loaded


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    """Redirect para a documentacao interativa."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["infra"])
async def health() -> HealthResponse:
    """Healthcheck leve (nao roda inferencia).

    Usado por load balancers e Kubernetes para detectar instancias quebradas.
    """
    return HealthResponse(
        status="ok" if state.get("model") is not None else "degraded",
        model_loaded=state.get("model") is not None,
    )


@app.get("/model/info", response_model=ModelInfo, tags=["infra"])
async def model_info() -> ModelInfo:
    """Retorna metadados do modelo atualmente carregado."""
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
    threshold: float = Query(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Limiar para converter probabilidade em classe. "
            "Time de retencao pode ajustar para ser mais ou menos conservador."
        ),
    ),
) -> PredictionOutput:
    """Predicao de churn para um unico cliente.

    Retorna a probabilidade (0 a 1) e a classe predita usando o threshold informado.
    """
    loaded = _get_loaded_model()

    # Pydantic ja validou os tipos; aqui so transformamos para o formato que
    # o pipeline sklearn espera (DataFrame de 1 linha).
    df = pd.DataFrame([cliente.model_dump()])

    try:
        # predict_proba retorna [[p_classe_0, p_classe_1]] para 1 linha.
        proba = float(loaded.model.predict_proba(df)[0][1])
    except Exception as e:
        logger.error(f"Erro durante inferencia: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na inferencia: {e}") from e

    prediction = int(proba >= threshold)

    return PredictionOutput(
        probability=proba,
        prediction=prediction,
        threshold_used=threshold,
        model_version=loaded.version,
    )
