"""Métricas, threshold, latência e baselines — Fase 1."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import OneClassSVM

from config import CONTAMINATION, LATENCY_RUNS, NYSTROEM_COMPONENTS, OCSVM_SAMPLE, SEED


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


def measure_latency(fn, sample, runs: int = LATENCY_RUNS) -> float:
    """Latência média em ms por chamada (batch=1 típico)."""
    start = time.perf_counter()
    for _ in range(runs):
        fn(sample)
    return (time.perf_counter() - start) / runs * 1000


def nystroem_gamma_scale(x: np.ndarray) -> float:
    """Replica gamma='scale' do SVC: 1 / (n_features * var(X))."""
    return 1.0 / (x.shape[1] * x.var())


def fit_isolation_forest(x_train: np.ndarray, seed: int = SEED):
    model = IsolationForest(
        contamination=CONTAMINATION,
        n_estimators=100,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train)
    return model


def predict_isolation_forest(model, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_pred = (model.predict(x_test) == -1).astype(int)
    scores = -model.score_samples(x_test)
    return y_pred, scores


def fit_ocsvm_sampled(x_train: np.ndarray, sample_n: int = OCSVM_SAMPLE, seed: int = SEED):
    rng = np.random.default_rng(seed)
    n = min(sample_n, len(x_train))
    idx = rng.choice(len(x_train), n, replace=False)
    model = OneClassSVM(kernel="rbf", nu=CONTAMINATION, gamma="scale")
    model.fit(x_train[idx])
    return model


def predict_ocsvm(model, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_pred = (model.predict(x_test) == -1).astype(int)
    scores = -model.decision_function(x_test)
    return y_pred, scores


def fit_ocsvm_fair(
    x_train: np.ndarray,
    seed: int = SEED,
    n_components: int = NYSTROEM_COMPONENTS,
):
    """One-Class SVM justo: Nystroem + SGDOneClassSVM no treino completo."""
    gamma = nystroem_gamma_scale(x_train)
    nystroem = Nystroem(gamma=gamma, random_state=seed, n_components=n_components)
    x_ny = nystroem.fit_transform(x_train)
    model = SGDOneClassSVM(nu=CONTAMINATION, random_state=seed)
    model.fit(x_ny)
    return nystroem, model


def predict_ocsvm_fair(nystroem, model, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_ny = nystroem.transform(x_test)
    y_pred = (model.predict(x_ny) == -1).astype(int)
    scores = -model.decision_function(x_ny)
    return y_pred, scores
