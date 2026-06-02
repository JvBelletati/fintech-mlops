"""Acoes a tomar quando drift e detectado.

Estrategias possiveis:
1. Criar um arquivo flag (`reports/DRIFT_DETECTED.flag`) que o CI/CD
   pode detectar e disparar retreino.
2. Logar um WARN/ERROR estruturado que o coletor (Datadog, Splunk)
   consegue rotear para Slack/PagerDuty.
3. Chamar diretamente um webhook (DRIFT_WEBHOOK_URL via env).

Para portfolio, implementamos as 3 opcoes; em producao real, uma escolha
arquitetural deve ser feita baseada no stack de observabilidade da empresa.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request

from src.utils.logger import get_logger

logger = get_logger(__name__)


def write_flag(flag_path: Path, drift_report: dict[str, Any]) -> Path:
    """Cria/atualiza o arquivo flag indicando drift."""
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "detected_at": datetime.now(timezone.utc).isoformat(),
        "report": drift_report,
    }
    flag_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return flag_path


def clear_flag(flag_path: Path) -> bool:
    """Remove o flag (chamado apos retreino bem-sucedido)."""
    if flag_path.exists():
        flag_path.unlink()
        return True
    return False


def send_webhook(url: str, payload: dict[str, Any], timeout: int = 5) -> bool:
    """POST simples para webhook (Slack, generic, etc.). Falha silenciosa."""
    try:
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=timeout):
            return True
    except Exception as e:
        logger.warning(f"Falha ao enviar webhook: {e}")
        return False


def alert(drift_report: dict[str, Any], flag_path: Path) -> dict[str, bool]:
    """Aciona todas as estrategias de alerta. Retorna dict com resultado de cada uma."""
    results: dict[str, bool] = {}

    # 1. Log estruturado
    logger.error(
        "DRIFT_DETECTED",
        extra={
            "drifted_features": [
                f["feature"] for f in drift_report["by_feature"] if f["drifted"]
            ],
            "drift_share": drift_report["drift_share"],
        },
    )
    results["logged"] = True

    # 2. Flag file (para CI/CD detectar)
    try:
        write_flag(flag_path, drift_report)
        results["flag_written"] = True
        logger.info(f"Flag de drift escrito em {flag_path}")
    except Exception as e:
        logger.error(f"Falha ao escrever flag: {e}")
        results["flag_written"] = False

    # 3. Webhook opcional
    webhook_url = os.getenv("DRIFT_WEBHOOK_URL")
    if webhook_url:
        results["webhook_sent"] = send_webhook(webhook_url, drift_report)
    else:
        results["webhook_sent"] = False  # nao configurado

    return results
