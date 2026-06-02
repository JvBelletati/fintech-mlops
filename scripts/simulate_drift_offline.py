"""Versao offline do simulate_drift.

Em vez de chamar a API, escreve direto em logs/predictions.jsonl
gerando dados drifted a partir do CSV bruto. Util no CI onde nao
ha API rodando.

USO:
    python scripts/simulate_drift_offline.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLS_API = [
    "Idade", "RendaMensal", "PercentualUtilizacaoLimite",
    "QtdTransacoesNegadas", "AnosDeRelacionamentoBanco",
    "JaUsouChequeEspecial", "QtdEmprestimos", "NumeroAtendimentos",
    "TMA", "IndiceSatisfacao", "Saldo", "CLTV", "CanalPref",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--intensity", type=float, default=1.0)
    ap.add_argument("--csv", default="data/raw/dados_clientes.csv")
    ap.add_argument("--out", default="logs/predictions.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv_path = PROJECT_ROOT / args.csv
    if not csv_path.exists():
        print(f"[error] CSV nao encontrado: {csv_path}", file=sys.stderr)
        return 1

    np.random.seed(args.seed)
    df = pd.read_csv(csv_path, encoding="utf-8-sig").dropna(subset=["Churn"])
    df = df[COLS_API].dropna().copy()
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)

    if args.intensity > 0:
        sample["RendaMensal"] = sample["RendaMensal"] * (1 - 0.4 * args.intensity)
        sample["IndiceSatisfacao"] = (sample["IndiceSatisfacao"] - args.intensity).clip(lower=1).astype(int)
        sample["Idade"] = (sample["Idade"] + int(10 * args.intensity)).clip(upper=120)
        sample["PercentualUtilizacaoLimite"] = (sample["PercentualUtilizacaoLimite"] + 0.3 * args.intensity).clip(0, 1)
        n_half = len(sample) // 2
        sample.iloc[:n_half, sample.columns.get_loc("CanalPref")] = "Ligacao"

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _, row in sample.iterrows():
            features = {}
            for k, v in row.items():
                if isinstance(v, np.integer | int):
                    features[k] = int(v)
                elif isinstance(v, np.floating | float):
                    features[k] = float(v)
                else:
                    features[k] = str(v)
            rec = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "features": features,
                "probability": 0.7,
                "prediction": 1,
                "threshold": 0.5,
                "model_version": "1",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[ok] {len(sample)} predicoes simuladas escritas em {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
