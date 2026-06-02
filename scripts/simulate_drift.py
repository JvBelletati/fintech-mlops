"""Simula drift na API enviando dados com distribuicao alterada.

Lemos amostras reais do dataset e injetamos um "shift" antes de enviar:
- Renda mensal divide por 2 (crise economica)
- Indice de satisfacao cai
- Idade aumenta (envelhecimento da base)
- Canal preferido muda de Push para Ligacao

Em producao, dados como esse simulam o que aconteceria, ex, num pos-pandemia
ou apos mudanca demografica do publico-alvo.

USO:
    # Garanta que a API esta rodando em http://localhost:8000
    python scripts/simulate_drift.py --n 200 --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_baseline(csv_path: Path) -> pd.DataFrame:
    """Le o dataset bruto. Mantem so as colunas que a API aceita."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df.dropna(subset=["Churn"])  # drop linhas sem target

    cols_api = [
        "Idade", "RendaMensal", "PercentualUtilizacaoLimite",
        "QtdTransacoesNegadas", "AnosDeRelacionamentoBanco",
        "JaUsouChequeEspecial", "QtdEmprestimos", "NumeroAtendimentos",
        "TMA", "IndiceSatisfacao", "Saldo", "CLTV", "CanalPref",
    ]
    return df[cols_api].dropna().copy()


def apply_drift(df: pd.DataFrame, intensity: float = 1.0) -> pd.DataFrame:
    """Aplica deformacoes ao DataFrame para simular drift.

    Args:
        df: dados originais.
        intensity: multiplica o efeito (0=sem drift, 1=padrao, 2=drift forte).
    """
    out = df.copy()
    # Renda cai (crise)
    out["RendaMensal"] = out["RendaMensal"] * (1 - 0.4 * intensity)
    # Satisfacao cai
    out["IndiceSatisfacao"] = (out["IndiceSatisfacao"] - intensity).clip(lower=1).astype(int)
    # Idade aumenta
    out["Idade"] = (out["Idade"] + int(10 * intensity)).clip(upper=120)
    # Utilizacao do limite sobe
    out["PercentualUtilizacaoLimite"] = (out["PercentualUtilizacaoLimite"] + 0.3 * intensity).clip(0, 1)
    # Canal muda: forca metade para Ligacao
    n = len(out) // 2
    out.iloc[:n, out.columns.get_loc("CanalPref")] = "Ligacao"
    return out


def send_predict(url: str, payload: dict, timeout: int = 5) -> tuple[bool, dict | str]:
    """Faz POST para /predict. Retorna (sucesso, resposta_ou_erro)."""
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/predict",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')}"
    except Exception as e:
        return False, str(e)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="Quantas predicoes enviar (default: 200)")
    ap.add_argument("--url", default="http://localhost:8000", help="URL base da API")
    ap.add_argument(
        "--intensity", type=float, default=1.0,
        help="Forca do drift (0=normal, 1=padrao, 2=forte)",
    )
    ap.add_argument(
        "--seed", type=int, default=42,
        help="Seed para reproducibilidade da amostragem",
    )
    ap.add_argument(
        "--csv", default="data/raw/dados_clientes.csv",
        help="Caminho do CSV base",
    )
    args = ap.parse_args()

    csv_path = PROJECT_ROOT / args.csv
    if not csv_path.exists():
        print(f"[error] CSV nao encontrado em {csv_path}", file=sys.stderr)
        return 1

    np.random.seed(args.seed)

    print(f"[info] Carregando baseline de {csv_path}")
    df = load_baseline(csv_path)
    print(f"[info] Baseline: {len(df)} linhas validas")

    # Amostra N e aplica drift
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
    drifted = apply_drift(sample, intensity=args.intensity) if args.intensity > 0 else sample

    print(f"[info] Enviando {len(drifted)} predicoes para {args.url} (intensity={args.intensity})")

    ok_count, fail_count = 0, 0
    for i, row in drifted.iterrows():
        payload = row.to_dict()
        # Converte numpy types para Python nativos
        payload = {k: (int(v) if isinstance(v, np.integer)
                       else float(v) if isinstance(v, np.floating)
                       else str(v) if isinstance(v, np.str_)
                       else v) for k, v in payload.items()}

        ok, resp = send_predict(args.url, payload)
        if ok:
            ok_count += 1
            if i < 3 or i % 50 == 0:
                print(f"  [{i+1}/{len(drifted)}] OK - prob={resp['probability']:.3f}")
        else:
            fail_count += 1
            print(f"  [{i+1}/{len(drifted)}] FAIL: {resp}")

    print(f"\n[ok] {ok_count}/{len(drifted)} sucessos | {fail_count} falhas")
    print("\nProximo passo: rodar `python scripts/check_drift.py` para detectar o drift.")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
