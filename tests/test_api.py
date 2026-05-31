"""Testes da API FastAPI.

Estrategia:
    - Usamos TestClient do FastAPI para simular requests sem subir o servidor.
    - O modelo e MOCKADO (substituido por um objeto fake) para os testes
      rodarem rapido e sem depender de MLflow.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api.model_loader import LoadedModel


@pytest.fixture
def fake_loaded_model():
    """Modelo mockado: sempre retorna prob 0.7 para churn."""
    fake_model = MagicMock()
    fake_model.predict_proba.return_value = np.array([[0.3, 0.7]])
    return LoadedModel(
        model=fake_model,
        name="fake-model",
        version="1",
        alias="staging",
        run_id="abc123",
        loaded_from="memory://test",
    )


@pytest.fixture
def client_with_model(fake_loaded_model):
    """TestClient com modelo mockado injetado no state.

    Importante: o lifespan do FastAPI roda no __enter__ do TestClient,
    e tenta carregar o modelo real (que nao existe nos testes), setando
    state['model'] = None. Por isso injetamos o mock DEPOIS de entrar no contexto.
    """
    with TestClient(api_main.app) as client:
        api_main.state["model"] = fake_loaded_model
        yield client
    api_main.state["model"] = None


@pytest.fixture
def client_without_model():
    """TestClient sem modelo (simula falha de startup)."""
    with TestClient(api_main.app) as client:
        api_main.state["model"] = None
        yield client


@pytest.fixture
def valid_payload():
    return {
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


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
class TestHealth:
    def test_health_ok_when_model_loaded(self, client_with_model):
        r = client_with_model.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

    def test_health_degraded_when_no_model(self, client_without_model):
        r = client_without_model.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False


# ---------------------------------------------------------------------------
# /model/info
# ---------------------------------------------------------------------------
class TestModelInfo:
    def test_returns_metadata(self, client_with_model):
        r = client_with_model.get("/model/info")
        assert r.status_code == 200
        body = r.json()
        assert body["name"] == "fake-model"
        assert body["version"] == "1"
        assert body["alias"] == "staging"

    def test_503_when_no_model(self, client_without_model):
        r = client_without_model.get("/model/info")
        assert r.status_code == 503


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------
class TestPredict:
    def test_valid_payload_returns_prediction(self, client_with_model, valid_payload):
        r = client_with_model.post("/predict", json=valid_payload)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["probability"] <= 1
        assert body["prediction"] in (0, 1)
        assert body["threshold_used"] == 0.5
        assert body["model_version"] == "1"
        assert body["prediction"] == 1
        assert abs(body["probability"] - 0.7) < 1e-6

    def test_custom_threshold_flips_prediction(self, client_with_model, valid_payload):
        r = client_with_model.post("/predict?threshold=0.8", json=valid_payload)
        assert r.status_code == 200
        body = r.json()
        assert body["prediction"] == 0
        assert body["threshold_used"] == 0.8

    def test_missing_field_returns_422(self, client_with_model, valid_payload):
        del valid_payload["Idade"]
        r = client_with_model.post("/predict", json=valid_payload)
        assert r.status_code == 422
        assert "Idade" in r.text

    def test_wrong_type_returns_422(self, client_with_model, valid_payload):
        valid_payload["Idade"] = "trinta"
        r = client_with_model.post("/predict", json=valid_payload)
        assert r.status_code == 422

    def test_out_of_range_returns_422(self, client_with_model, valid_payload):
        valid_payload["IndiceSatisfacao"] = 10
        r = client_with_model.post("/predict", json=valid_payload)
        assert r.status_code == 422

    def test_invalid_canal_returns_422(self, client_with_model, valid_payload):
        valid_payload["CanalPref"] = "Pombo-correio"
        r = client_with_model.post("/predict", json=valid_payload)
        assert r.status_code == 422

    def test_503_when_no_model(self, client_without_model, valid_payload):
        r = client_without_model.post("/predict", json=valid_payload)
        assert r.status_code == 503

    def test_invalid_threshold_returns_422(self, client_with_model, valid_payload):
        r = client_with_model.post("/predict?threshold=1.5", json=valid_payload)
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# /
# ---------------------------------------------------------------------------
class TestRoot:
    def test_redirects_to_docs(self, client_with_model):
        r = client_with_model.get("/", follow_redirects=False)
        assert r.status_code in (307, 308)
        assert r.headers["location"] == "/docs"
