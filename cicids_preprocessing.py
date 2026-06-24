"""Pré-processamento CICIDS2017 — Fase 1."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import DATA_CICIDS, SEED

LABEL_COL = "Label"
TRAIN_FILE = "Monday-WorkingHours.pcap_ISCX.csv"
TEST_FILE = "Friday-WorkingHours.pcap_ISCX.csv"
EXPECTED_FEATURES = 78


def clean_cicids(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza padrão para qualquer arquivo do CICIDS2017."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")
    return df


@dataclass
class CicidsData:
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_test: pd.Series
    df_test: pd.DataFrame
    feature_columns: list[str]
    input_dim: int
    scaler: StandardScaler
    train_medians: pd.Series


def load_cicids(
    data_dir: str = DATA_CICIDS,
    train_sample: int | None = None,
    test_sample: int | None = None,
) -> CicidsData:
    """Carrega, limpa e normaliza Monday (treino) e Friday (teste)."""
    df_train = pd.read_csv(data_dir + TRAIN_FILE, low_memory=False)
    df_test = pd.read_csv(data_dir + TEST_FILE, low_memory=False)

    df_train = clean_cicids(df_train)
    df_test = clean_cicids(df_test)

    if train_sample and len(df_train) > train_sample:
        df_train = df_train.sample(n=train_sample, random_state=SEED)
    if test_sample and len(df_test) > test_sample:
        df_test = df_test.sample(n=test_sample, random_state=SEED)

    df_train = df_train[df_train[LABEL_COL] == "BENIGN"]
    X_train = df_train.drop(columns=[LABEL_COL])
    y_test = (df_test[LABEL_COL] != "BENIGN").astype(int)
    X_test = df_test.drop(columns=[LABEL_COL])

    common_cols = X_train.columns.intersection(X_test.columns)
    X_train = X_train[common_cols]
    X_test = X_test[common_cols]

    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    input_dim = X_train.shape[1]
    if input_dim != EXPECTED_FEATURES:
        raise ValueError(
            f"Esperado {EXPECTED_FEATURES} features CICIDS2017, obtido {input_dim}. "
            "Verifique os arquivos em data/cicids2017/."
        )

    return CicidsData(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_test=y_test.reset_index(drop=True),
        df_test=df_test,
        feature_columns=list(common_cols),
        input_dim=input_dim,
        scaler=scaler,
        train_medians=train_medians,
    )
