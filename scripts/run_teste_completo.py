"""Teste completo — Fase 1 (CICIDS2017), dataset inteiro, 100 épocas.

Alinhado ao notebook notebooks/fase1_cicids2017.ipynb (fonte de verdade).
Arquitetura final: LAUDS sem BatchNorm + baselines justos (SVM Nystroem, vanilla AE).

Cria: outputs/teste_completo/YYYY-MM-DD_HH-MM-SS/fase1/

Opcional: RUN_MULTISEED=1 para o loop de 10 seeds (caro; padrão do artigo no notebook).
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
            "descricao": (
                "Teste completo Fase 1 — CICIDS2017, LAUDS-sem-BN + baselines justos"
            ),
            "fases": ["fase1"],
            "use_sampling": False,
            "epochs": EPOCHS,
            "arquitetura_final": "LAUDS sem BatchNorm",
        },
    )
    activate_session(session)
    os.environ["RUN_MODE"] = "completo"
    os.environ["USE_SAMPLING"] = "0"
    os.environ["EPOCHS"] = str(EPOCHS)
    # Multi-seed é opcional no CLI (o notebook já gera results_multiseed.json)
    os.environ.setdefault("RUN_MULTISEED", "0")

    print(f"Pasta desta execução: {session.run_dir}")
    print("=" * 60)
    print("\n>>> FASE 1 — CICIDS2017 (pipeline = notebook)")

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
    print("Fonte de verdade experimental: notebooks/fase1_cicids2017.ipynb")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
