"""Gerencia pastas de execução com data/hora para teste rápido e completo."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

OUTPUTS_ROOT = Path("outputs")
MODES = {"rapido": "teste_rapido", "completo": "teste_completo"}


@dataclass
class RunSession:
    mode: str
    run_dir: Path
    fase1_dir: Path
    fase2_dir: Path

    @property
    def model_fase1(self) -> Path:
        """LAUDS preliminar (com BatchNorm)."""
        return self.fase1_dir / "autoencoder_cicids.keras"

    @property
    def model_no_bn(self) -> Path:
        """LAUDS final (sem BatchNorm) — arquitetura proposta."""
        return self.fase1_dir / "lauds_no_bn.keras"

    @property
    def model_vanilla(self) -> Path:
        return self.fase1_dir / "autoencoder_vanilla.keras"

    @property
    def model_fase2(self) -> Path:
        return self.fase2_dir / "autoencoder_toniot.keras"

    @property
    def results_fase1(self) -> Path:
        return self.fase1_dir / "results_fase1.json"

    @property
    def results_multiseed(self) -> Path:
        return self.fase1_dir / "results_multiseed.json"

    @property
    def results_fase2(self) -> Path:
        return self.fase2_dir / "results_fase2.json"

    @property
    def run_info(self) -> Path:
        return self.run_dir / "run_info.json"


def create_run_session(mode: str, extra: dict | None = None) -> RunSession:
    """Cria outputs/teste_{rapido|completo}/YYYY-MM-DD_HH-MM-SS/."""
    if mode not in MODES:
        raise ValueError(f"mode deve ser 'rapido' ou 'completo', recebido: {mode}")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = OUTPUTS_ROOT / MODES[mode] / timestamp
    fase1_dir = run_dir / "fase1"
    fase2_dir = run_dir / "fase2"
    fase1_dir.mkdir(parents=True, exist_ok=True)
    fase2_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "mode": mode,
        "pasta": MODES[mode],
        "timestamp": timestamp,
        "criado_em": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    return RunSession(mode=mode, run_dir=run_dir, fase1_dir=fase1_dir, fase2_dir=fase2_dir)


def activate_session(session: RunSession) -> None:
    """Define variáveis de ambiente usadas pelos scripts de fase."""
    import os

    os.environ["RUN_DIR"] = str(session.run_dir)
    os.environ["OUTPUT_FASE1"] = str(session.fase1_dir) + "/"
    os.environ["OUTPUT_FASE2"] = str(session.fase2_dir) + "/"
    os.environ["MODEL_CICIDS"] = str(session.model_fase1)
    os.environ["MODEL_NO_BN"] = str(session.model_no_bn)
    os.environ["MODEL_VANILLA"] = str(session.model_vanilla)
    os.environ["MODEL_TON_IOT"] = str(session.model_fase2)
    os.environ["RESULTS_FASE1"] = str(session.results_fase1)
    os.environ["RESULTS_MULTISEED"] = str(session.results_multiseed)
    os.environ["RESULTS_FASE2"] = str(session.results_fase2)


def load_session_from_env() -> RunSession | None:
    import os

    run_dir = Path(os.environ["RUN_DIR"]) if "RUN_DIR" in os.environ else None
    if run_dir is None or not run_dir.exists():
        return None
    mode = "rapido" if "teste_rapido" in run_dir.parts else "completo"
    return RunSession(
        mode=mode,
        run_dir=run_dir,
        fase1_dir=run_dir / "fase1",
        fase2_dir=run_dir / "fase2",
    )
