"""Teste completo — Fase 1 (CICIDS2017), dataset inteiro, 100 épocas.

Cria: outputs/teste_completo/YYYY-MM-DD_HH-MM-SS/fase1/
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import EPOCHS  # noqa: E402
from run_session import activate_session, create_run_session  # noqa: E402

PYTHON = sys.executable


def main() -> int:
    session = create_run_session(
        "completo",
        extra={
            "descricao": "Teste completo Fase 1 — CICIDS2017, 100 épocas",
            "fases": ["fase1"],
            "use_sampling": False,
            "epochs": EPOCHS,
        },
    )
    activate_session(session)
    os.environ["RUN_MODE"] = "completo"
    os.environ["USE_SAMPLING"] = "0"
    os.environ["EPOCHS"] = str(EPOCHS)

    print(f"Pasta desta execução: {session.run_dir}")
    print("=" * 60)
    print("\n>>> FASE 1 — CICIDS2017")

    result = subprocess.run(
        [PYTHON, str(ROOT / "scripts" / "run_fase1.py")],
        cwd=ROOT,
        env=os.environ.copy(),
    )
    if result.returncode != 0:
        return result.returncode

    print("\n" + "=" * 60)
    print("TESTE COMPLETO CONCLUÍDO")
    print(f"Resultados em: {session.run_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
