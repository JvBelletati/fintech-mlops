"""Detecta drift entre os dados de treino e as predicoes em producao.

Le:
- `data/processed/train.csv` -> baseline (referencia)
- `logs/predictions.jsonl`   -> features de producao recentes

Faz:
- KS test (numericas) + chi-square (categoricas)
- Se drift detectado, gera relatorio em `reports/drift_report.json` e
  aciona `src.monitoring.alert.alert()` (flag, log, webhook opcional).

Uso:
    python scripts/check_drift.py
    python scripts/check_drift.py --alpha 0.01  # mais conservador
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring.alert import alert  # noqa: E402
from src.monitoring.drift import detect_drift  # noqa: E402
from src.utils.config import load_params  # noqa: E402


def load_production_features(log_path: Path) -> pd.DataFrame:
    """Le o JSONL de predicoes e extrai apenas o dict 'features' de cada linha."""
    if not log_path.exists():
        raise FileNotFoundError(
            f"Log de predicoes nao encontrado: {log_path}. "
            "Rode a API e faca algumas predicoes primeiro "
            "(ex: scripts/simulate_drift.py)."
        )
    rows = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "features" in obj:
                    rows.append(obj["features"])
            except json.JSONDecodeError:
                continue
    if not rows:
        raise ValueError(f"Log {log_path} esta vazio ou sem features validas.")
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05, help="Nivel de significancia (default 0.05)")
    ap.add_argument("--log", default="logs/predictions.jsonl", help="Caminho do JSONL de predicoes")
    ap.add_argument("--reference", default="data/processed/train.csv",
                    help="Caminho do CSV de referencia (treino)")
    args = ap.parse_args()

    params = load_params()
    numeric = params["preprocess"]["numeric_features"]
    categorical = params["preprocess"]["categorical_features"]

    ref_path = PROJECT_ROOT / args.reference
    log_path = PROJECT_ROOT / args.log

    print(f"[info] Carregando referencia: {ref_path}")
    reference = pd.read_csv(ref_path)
    print(f"[info] Referencia: {len(reference)} linhas")

    print(f"[info] Carregando producao: {log_path}")
    current = load_production_features(log_path)
    print(f"[info] Producao: {len(current)} predicoes")

    print(f"[info] Rodando deteccao (alpha={args.alpha})...")
    report = detect_drift(
        reference=reference,
        current=current,
        numeric_features=numeric,
        categorical_features=categorical,
        alpha=args.alpha,
    )

    print("")
    print("=" * 70)
    print(f"  {report.n_drifted} de {report.n_features} features com drift")
    print(f"  drift_share = {report.drift_share:.2%}")
    print(f"  has_drift   = {report.has_drift}")
    print("=" * 70)
    for f in report.by_feature:
        icon = "[DRIFT]" if f.drifted else "[ok]   "
        print(f"  {icon} {f.feature:30} ({f.method:5}) p={f.p_value:.4f}")
    print("=" * 70)

    # Salva o relatorio em reports/
    report_path = PROJECT_ROOT / "reports" / "drift_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"[ok] Relatorio salvo em {report_path}")

    # Se houve drift, aciona alerta
    flag_path = PROJECT_ROOT / "reports" / "DRIFT_DETECTED.flag"
    if report.has_drift:
        print("[ALERT] Drift detectado, acionando alertas...")
        alert(report.to_dict(), flag_path)
        return 2  # exit code 2 = drift (CI/CD pode detectar)
    else:
        if flag_path.exists():
            flag_path.unlink()
            print("[info] Flag de drift antigo removido (nao ha mais drift).")
        return 0


if __name__ == "__main__":
    sys.exit(main())
