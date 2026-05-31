"""Normaliza caminhos absolutos em mlruns/ para serem portaveis.

PROBLEMA:
    MLflow com backend `file://` salva o caminho absoluto onde os artefatos
    moram, ex: `file:///C:/Users/joao/.../mlruns/0/abc.../artifacts`.
    Esse caminho fica gravado nos `meta.yaml` dentro de mlruns/.

    Quando voce monta `mlruns/` como volume num container Linux (`/app/mlruns`),
    o MLflow tenta abrir o caminho velho (`/C:/Users/...`) e falha.

SOLUCAO:
    Este script reescreve todos os `meta.yaml` em mlruns/ para usar um path
    "alvo" (target) - tipicamente o path onde o mlruns vai morar.

USO:
    # Normalizar para o caminho do container (rodar no host antes de subir o Docker):
    python scripts/fix_mlruns_paths.py --target /app/mlruns

    # Voltar para o caminho do host (rodar para abrir mlflow ui local):
    python scripts/fix_mlruns_paths.py --target $PWD/mlruns

    # No container, o entrypoint roda automaticamente com /app/mlruns.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def fix_meta_yaml(meta_path: Path, target_prefix: str) -> bool:
    """Reescreve um meta.yaml para usar `target_prefix` como raiz do mlruns."""
    content = meta_path.read_text(encoding="utf-8")
    original = content

    # Padrao 1: file:///qualquer/coisa/mlruns/<resto>
    pattern_uri = re.compile(r"file://[^\s\"]*?/mlruns/")
    content = pattern_uri.sub(f"file://{target_prefix}/", content)

    # Padrao 2: paths absolutos sem file:// (artifact_location pode aparecer assim)
    # Captura "/algo/mlruns/" ou "C:/algo/mlruns/" no inicio de uma linha (apos `: `)
    pattern_plain = re.compile(r"(?<=: )(?:[A-Za-z]:)?/[^\s\"]*?/mlruns/")
    content = pattern_plain.sub(f"{target_prefix}/", content)

    if content == original:
        return False

    meta_path.write_text(content, encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mlruns-dir", default="mlruns", help="Pasta mlruns a normalizar (default: ./mlruns)")
    ap.add_argument(
        "--target",
        required=True,
        help="Prefixo absoluto onde o mlruns vai morar (ex: /app/mlruns no container).",
    )
    args = ap.parse_args()

    root = Path(args.mlruns_dir).resolve()
    if not root.exists():
        print(f"[error] {root} nao existe.", file=sys.stderr)
        return 1

    # Normaliza o target (sempre POSIX forward-slash, sem trailing slash)
    target = args.target.replace("\\", "/").rstrip("/")

    print(f"[info] Normalizando paths em {root}")
    print(f"[info] Target prefix: {target}")
    meta_files = list(root.rglob("meta.yaml"))
    print(f"[info] Encontrados {len(meta_files)} arquivos meta.yaml")

    changed = 0
    for meta in meta_files:
        if fix_meta_yaml(meta, target):
            changed += 1
            print(f"  fixed: {meta.relative_to(root)}")

    print(f"[ok] {changed}/{len(meta_files)} arquivos atualizados.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
