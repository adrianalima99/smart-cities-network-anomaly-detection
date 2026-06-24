"""Teste rápido (~10 min) — Fase 1 com amostragem.

Cria: outputs/teste_rapido/YYYY-MM-DD_HH-MM-SS/fase1/
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import RAPID_EPOCHS  # noqa: E402
from run_session import activate_session, create_run_session  # noqa: E402

PYTHON = sys.executable


def main() -> int:
    session = create_run_session(
        "rapido",
        extra={
            "descricao": "Teste rápido (~10 min) — amostragem + 5 épocas",
            "fases": ["fase1"],
            "use_sampling": True,
            "epochs": RAPID_EPOCHS,
        },
    )
    activate_session(session)
    os.environ["RUN_MODE"] = "rapido"
    os.environ["USE_SAMPLING"] = "1"
    os.environ["EPOCHS"] = str(RAPID_EPOCHS)

    print(f"Pasta desta execução: {session.run_dir}")
    print("=" * 60)

    result = subprocess.run(
        [PYTHON, str(ROOT / "scripts" / "run_fase1.py")],
        cwd=ROOT,
        env=os.environ.copy(),
    )
    if result.returncode != 0:
        return result.returncode

    print("\n" + "=" * 60)
    print("TESTE RÁPIDO CONCLUÍDO")
    print(f"Resultados em: {session.run_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
