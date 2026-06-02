"""Logger estruturado JSON para predicoes em producao.

Cada chamada a /predict gera uma linha JSON em logs/predictions.jsonl com:
- timestamp UTC
- features de input (sem PII porque o ClienteInput ja nao tem PII)
- probability + prediction + threshold
- model_version

Esse log e a base para deteccao de drift na Fase 6.

Decisoes:
- JSONL (JSON-lines): uma linha por predicao. Padrao da industria.
- Escreve direto em disco, sem buffer. Em alta volumetria, trocar por
  agregador (Fluentd, Vector, Datadog Agent) que faz buffer + envio batch.
- Failures em log NAO podem quebrar a API.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Lock para evitar linhas misturadas se varios workers escreverem ao mesmo tempo.
# Em producao real, cada worker deve ter um arquivo proprio ou usar logging stdlib.
_LOCK = threading.Lock()


class PredictionLogger:
    """Loga cada predicao como JSONL."""

    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_prediction(
        self,
        features: dict[str, Any],
        probability: float,
        prediction: int,
        threshold: float,
        model_version: str,
    ) -> None:
        """Acrescenta uma linha JSONL ao log."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "features": features,
            "probability": probability,
            "prediction": prediction,
            "threshold": threshold,
            "model_version": model_version,
        }
        try:
            with _LOCK, self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            # Falha em logging NAO deve quebrar a API.
            logger.error(f"Falha ao logar predicao: {e}")
