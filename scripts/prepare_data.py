"""Prepara CSVs do CICIDS2017 conforme estrutura da documentação."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CICIDS = DATA / "cicids2017"
ARCHIVE = ROOT / "nao_precisa" / "dados" / "archive"


def combine_day(pattern: str, output_name: str) -> None:
    files = sorted(ARCHIVE.glob(pattern))
    if not files:
        print(f"Nenhum arquivo encontrado para {pattern}")
        return
    CICIDS.mkdir(parents=True, exist_ok=True)
    dfs = [pd.read_csv(f, low_memory=False) for f in files]
    out = CICIDS / output_name
    pd.concat(dfs, ignore_index=True).to_csv(out, index=False)
    print(f"{output_name}: {len(dfs)} arquivo(s), {sum(len(d) for d in dfs)} linhas → {out}")


def main() -> None:
    CICIDS.mkdir(parents=True, exist_ok=True)
    monday_src = ARCHIVE / "Monday-WorkingHours.pcap_ISCX.csv"
    monday_dst = CICIDS / "Monday-WorkingHours.pcap_ISCX.csv"
    if not monday_dst.exists() and monday_src.exists():
        monday_dst.write_bytes(monday_src.read_bytes())
        print(f"Monday copiado → {monday_dst}")

    for name in ["Tuesday-WorkingHours.pcap_ISCX.csv", "Wednesday-workingHours.pcap_ISCX.csv"]:
        src = ARCHIVE / name
        dst = CICIDS / name
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())

    combine_day("Friday*.csv", "Friday-WorkingHours.pcap_ISCX.csv")
    combine_day("Thursday*.csv", "Thursday-WorkingHours.pcap_ISCX.csv")


if __name__ == "__main__":
    main()
