"""Helpers de treino e avaliação AE — compartilhados entre CLI e notebook."""
from __future__ import annotations

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from config import (
    BATCH_SIZE,
    EPOCHS,
    ES_MIN_DELTA,
    ES_START_FROM_EPOCH,
    PATIENCE_ES,
    PATIENCE_LR,
    PERCENTILE,
    PREDICT_BATCH,
    VAL_SPLIT,
)
from evaluation import evaluate_model, reconstruction_mse


def make_ae_callbacks(verbose: int = 1):
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE_ES,
            min_delta=ES_MIN_DELTA,
            start_from_epoch=ES_START_FROM_EPOCH,
            restore_best_weights=True,
            verbose=verbose,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=PATIENCE_LR,
            min_lr=1e-6,
            verbose=verbose,
        ),
    ]


def train_autoencoder(model, x_train, epochs: int | None = None, verbose: int = 1):
    """Treina AE com o protocolo padrão do notebook (val_split, ES, RL)."""
    history = model.fit(
        x_train,
        x_train,
        epochs=epochs if epochs is not None else EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=make_ae_callbacks(verbose=verbose),
        verbose=verbose,
    )
    return history


def val_split_tail(x_train: np.ndarray, val_split: float = VAL_SPLIT) -> np.ndarray:
    n_val = int(len(x_train) * val_split)
    return x_train[-n_val:]


def evaluate_ae_mse(
    model,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    percentile: int = PERCENTILE,
) -> dict:
    """MSE em val/teste, threshold a priori e métricas."""
    x_val = val_split_tail(x_train)
    mse_val = reconstruction_mse(
        x_val, model.predict(x_val, batch_size=PREDICT_BATCH, verbose=0)
    )
    mse_test = reconstruction_mse(
        x_test, model.predict(x_test, batch_size=PREDICT_BATCH, verbose=0)
    )
    threshold = float(np.percentile(mse_val, percentile))
    y_pred = (mse_test > threshold).astype(int)
    metrics = evaluate_model(y_test, y_pred, mse_test)
    return {
        "mse_val": mse_val,
        "mse_test": mse_test,
        "threshold": threshold,
        "y_pred": y_pred,
        "metrics": metrics,
    }
