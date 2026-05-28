"""Pre-commit local: roda os mesmos checks do CI antes de voce dar push.

Uso (da raiz do projeto, com venv ativo):
    python scripts/check.py

Por que sys.executable?
    Usamos `sys.executable` em vez de "python" para garantir que rodamos
    com o MESMO Python que invocou este script. Isso evita o classico
    "modulo nao encontrado" quando o `python` do PATH e diferente do
    Python do venv.
"""
from __future__ import annotations

import os
import subprocess
import sys


def check_venv() -> bool:
    """Avisa se o venv parece nao estar ativo (heuristica)."""
    in_venv = (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
        or os.environ.get("VIRTUAL_ENV") is not None
    )
    if not in_venv:
        print("=" * 60)
        print("  ATENCAO: venv nao parece ativo")
        print("=" * 60)
        print("  Rode:  .\\venv\\Scripts\\Activate.ps1   (PowerShell)")
        print("         ou: source venv/bin/activate   (Linux/Mac)")
        print()
        print(f"  Python em uso: {sys.executable}")
        print()
    return in_venv


def run(args: list[str], label: str) -> bool:
    cmd = [sys.executable, "-m", *args]
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print("=" * 60)
    result = subprocess.run(cmd, check=False)
    ok = result.returncode == 0
    print(f"\n[{label}] {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    check_venv()
    checks = [
        (["ruff", "check", "."], "ruff"),
        (["pytest", "-q"], "pytest"),
    ]
    results = [run(args, label) for args, label in checks]
    print("\n" + "=" * 60)
    if all(results):
        print("Tudo passou. Seguro fazer git push.")
        return 0
    print("Algum check falhou. Corrija antes de pushar.")
    print()
    print("Dica: se aparecer 'No module named ruff/pytest',")
    print("seu venv pode nao estar ativo. Rode:")
    print("  .\\venv\\Scripts\\Activate.ps1")
    print("  pip install -r requirements.txt")
    return 1


if __name__ == "__main__":
    sys.exit(main())
