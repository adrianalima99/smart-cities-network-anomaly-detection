"""Métricas e calibração de threshold — Fase 1."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def reconstruction_mse(x: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.power(x - x_pred, 2), axis=1)


def calibrate_threshold(mse_val: np.ndarray, percentiles: list[int] | None = None) -> dict:
    percentiles = percentiles or [90, 95, 99]
    return {p: float(np.percentile(mse_val, p)) for p in percentiles}


def evaluate_thresholds(
    mse_test: np.ndarray,
    y_test: np.ndarray,
    mse_val: np.ndarray,
    percentiles: list[int] | None = None,
) -> dict:
    percentiles = percentiles or [90, 95, 99]
    results = {}
    for p in percentiles:
        t = np.percentile(mse_val, p)
        y_pred = (mse_test > t).astype(int)
        results[p] = {
            "threshold": float(t),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
    return results


def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_test, scores)),
        "auc_pr": float(average_precision_score(y_test, scores)),
    }
