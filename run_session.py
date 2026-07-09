"""Gerencia pastas de execução datadas em resultados/.

Cada run (notebook ou CLI) cria:
  resultados/YYYY-MM-DD_HH-MM-SS/
    run_info.json
    *.pdf, *.csv, results_fase1.json, ...

Modelos canônicos ficam em ./models/ (não dentro da pasta datada).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RESULTADOS_ROOT = Path("resultados")


@dataclass
class RunSession:
    mode: str
    run_dir: Path

    @property
    def results_json(self) -> Path:
        return self.run_dir / "results_fase1.json"

    @property
    def results_multiseed(self) -> Path:
        return self.run_dir / "results_multiseed.json"

    @property
    def run_info(self) -> Path:
        return self.run_dir / "run_info.json"

    # Aliases de compatibilidade com código antigo
    @property
    def fase1_dir(self) -> Path:
        return self.run_dir


def create_run_session(mode: str = "completo", extra: dict | None = None) -> RunSession:
    """Cria resultados/YYYY-MM-DD_HH-MM-SS/ para esta execução."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RESULTADOS_ROOT / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "mode": mode,
        "timestamp": timestamp,
        "criado_em": datetime.now().isoformat(timespec="seconds"),
        "pasta": str(run_dir).replace("\\", "/"),
        **(extra or {}),
    }
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    return RunSession(mode=mode, run_dir=run_dir)


def activate_session(session: RunSession) -> None:
    """Define variáveis de ambiente usadas pelo pipeline."""
    import os

    from config import MODEL_CICIDS, MODEL_NO_BN, MODEL_VANILLA

    out = str(session.run_dir).replace("\\", "/")
    if not out.endswith("/"):
        out += "/"

    os.environ["RUN_DIR"] = str(session.run_dir)
    os.environ["OUTPUT_DIR"] = out
    os.environ["OUTPUT_FASE1"] = out  # compat notebook/CLI
    os.environ["RESULTS_FASE1"] = str(session.results_json)
    os.environ["RESULTS_MULTISEED"] = str(session.results_multiseed)
    # Modelos canônicos em ./models/ (não na pasta datada)
    os.environ["MODEL_CICIDS"] = MODEL_CICIDS
    os.environ["MODEL_NO_BN"] = MODEL_NO_BN
    os.environ["MODEL_VANILLA"] = MODEL_VANILLA


def load_session_from_env() -> RunSession | None:
    import os

    run_dir = Path(os.environ["RUN_DIR"]) if "RUN_DIR" in os.environ else None
    if run_dir is None or not run_dir.exists():
        return None
    mode = os.environ.get("RUN_MODE", "completo")
    return RunSession(mode=mode, run_dir=run_dir)
