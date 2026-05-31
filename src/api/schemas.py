"""Schemas Pydantic para validacao de input/output da API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClienteInput(BaseModel):
    """Features de entrada para predicao de churn."""

    Idade: int = Field(..., ge=18, le=120, description="Idade do cliente em anos")
    RendaMensal: float = Field(..., ge=0, description="Renda mensal em reais")
    PercentualUtilizacaoLimite: float = Field(
        ..., ge=0, le=1, description="Percentual do limite usado (0 a 1)"
    )
    QtdTransacoesNegadas: int = Field(..., ge=0, description="Transacoes negadas no ultimo mes")
    AnosDeRelacionamentoBanco: float = Field(..., ge=0, description="Tempo de relacionamento (anos)")
    JaUsouChequeEspecial: int = Field(..., ge=0, le=1, description="0=nao, 1=sim")
    QtdEmprestimos: int = Field(..., ge=0, description="Quantidade de emprestimos ativos")
    NumeroAtendimentos: int = Field(..., ge=0, description="Atendimentos no SAC nos ultimos 12 meses")
    TMA: float = Field(..., ge=0, description="Tempo medio de atendimento (segundos)")
    IndiceSatisfacao: int = Field(..., ge=1, le=5, description="NPS de 1 a 5")
    Saldo: float = Field(..., description="Saldo atual em conta (pode ser negativo)")
    CLTV: float = Field(..., ge=0, description="Customer Lifetime Value")
    CanalPref: Literal["Push", "Email", "SMS", "App", "Telefone"] = Field(
        ..., description="Canal de comunicacao preferido"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Idade": 35,
                    "RendaMensal": 8000.0,
                    "PercentualUtilizacaoLimite": 0.45,
                    "QtdTransacoesNegadas": 1,
                    "AnosDeRelacionamentoBanco": 4.5,
                    "JaUsouChequeEspecial": 0,
                    "QtdEmprestimos": 1,
                    "NumeroAtendimentos": 3,
                    "TMA": 12.0,
                    "IndiceSatisfacao": 4,
                    "Saldo": 5500.0,
                    "CLTV": 75.0,
                    "CanalPref": "Push",
                }
            ]
        }
    }


class PredictionOutput(BaseModel):
    """Resposta do endpoint /predict."""

    # Pydantic v2 reserva o prefixo `model_` por default; liberamos aqui.
    model_config = {"protected_namespaces": ()}

    probability: float = Field(..., ge=0, le=1, description="Probabilidade de churn (0 a 1)")
    prediction: int = Field(..., ge=0, le=1, description="Classe predita (1 = vai dar churn)")
    threshold_used: float = Field(..., ge=0, le=1, description="Threshold aplicado a probability")
    model_version: str = Field(..., description="Versao do modelo carregado")


class HealthResponse(BaseModel):
    """Resposta do endpoint /health."""

    model_config = {"protected_namespaces": ()}

    status: Literal["ok", "degraded"] = "ok"
    model_loaded: bool


class ModelInfo(BaseModel):
    """Metadados do modelo em producao."""

    model_config = {"protected_namespaces": ()}

    name: str
    version: str
    alias: str
    run_id: str | None = None
    loaded_from: str
