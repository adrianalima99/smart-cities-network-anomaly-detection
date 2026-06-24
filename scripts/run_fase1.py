"""Executa pipeline completo da Fase 1 (CICIDS2017)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, roc_curve  # noqa: E402
from sklearn.svm import OneClassSVM  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: E402

from autoencoder_utils import build_autoencoder  # noqa: E402
from cicids_preprocessing import load_cicids  # noqa: E402
from config import (  # noqa: E402
    BATCH_SIZE,
    CONTAMINATION,
    EPOCHS,
    LATENCY_RUNS,
    ES_MIN_DELTA,
    LATENT_DIM,
    OCSVM_SAMPLE,
    PATIENCE_ES,
    PATIENCE_LR,
    PERCENTILE,
    PREDICT_BATCH,
    SEED,
    TEST_SAMPLE_N,
    TRAIN_SAMPLE_N,
    USE_SAMPLING,
    VAL_SPLIT,
)
from evaluation import evaluate_model, evaluate_thresholds, reconstruction_mse  # noqa: E402


def _path(name: str, default: str) -> str:
    return os.environ.get(name, default)


def main() -> int:
    output_dir = _path("OUTPUT_FASE1", "./outputs/fase1/")
    model_path = _path("MODEL_CICIDS", "./models/autoencoder_cicids.keras")
    results_path = _path("RESULTS_FASE1", "./outputs/fase1/results_fase1.json")

    epochs = int(os.environ.get("EPOCHS", EPOCHS))
    use_sampling = os.environ.get("USE_SAMPLING", "1" if USE_SAMPLING else "0") == "1"

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(Path(model_path).parent, exist_ok=True)

    print("=== FASE 1 — CICIDS2017 ===")
    print(f"Saída: {output_dir}")
    data = load_cicids(
        train_sample=TRAIN_SAMPLE_N if use_sampling else None,
        test_sample=TEST_SAMPLE_N if use_sampling else None,
    )
    print(f"Treino: {data.X_train_scaled.shape} | Teste: {data.X_test_scaled.shape}")
    latent_dim = int(os.environ.get("LATENT_DIM", LATENT_DIM))
    print(f"Amostragem: {'sim' if use_sampling else 'não'} | Épocas: {epochs} | Latente: {latent_dim}")

    model = build_autoencoder(data.input_dim, latent_dim, "autoencoder_cicids")
    history = model.fit(
        data.X_train_scaled,
        data.X_train_scaled,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=[
            EarlyStopping(
                "val_loss",
                patience=PATIENCE_ES,
                min_delta=ES_MIN_DELTA,
                start_from_epoch=15,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau("val_loss", factor=0.5, patience=PATIENCE_LR, min_lr=1e-6, verbose=1),
        ],
        verbose=1,
    )
    model.save(model_path)

    n_val = int(len(data.X_train_scaled) * VAL_SPLIT)
    mse_val = reconstruction_mse(
        data.X_train_scaled[-n_val:],
        model.predict(data.X_train_scaled[-n_val:], batch_size=PREDICT_BATCH, verbose=0),
    )
    mse_test = reconstruction_mse(
        data.X_test_scaled,
        model.predict(data.X_test_scaled, batch_size=PREDICT_BATCH, verbose=0),
    )

    results_threshold = evaluate_thresholds(mse_test, data.y_test.values, mse_val)
    threshold = results_threshold[PERCENTILE]["threshold"]
    y_pred = (mse_test > threshold).astype(int)
    metrics_ae = evaluate_model(data.y_test.values, y_pred, mse_test)

    iso = IsolationForest(contamination=CONTAMINATION, n_estimators=100, random_state=SEED, n_jobs=-1)
    iso.fit(data.X_train_scaled)
    y_iso = (iso.predict(data.X_test_scaled) == -1).astype(int)
    scores_iso = -iso.score_samples(data.X_test_scaled)

    idx = np.random.choice(len(data.X_train_scaled), min(OCSVM_SAMPLE, len(data.X_train_scaled)), replace=False)
    ocsvm = OneClassSVM(kernel="rbf", nu=CONTAMINATION, gamma="scale")
    ocsvm.fit(data.X_train_scaled[idx])
    y_svm = (ocsvm.predict(data.X_test_scaled) == -1).astype(int)
    scores_svm = -ocsvm.decision_function(data.X_test_scaled)
    metrics_iso = evaluate_model(data.y_test.values, y_iso, scores_iso)
    metrics_svm = evaluate_model(data.y_test.values, y_svm, scores_svm)

    print(classification_report(data.y_test, y_pred, target_names=["Normal", "Anomalia"]))
    print(f"Autoencoder — F1: {metrics_ae['f1']:.4f} | AUC-ROC: {metrics_ae['auc_roc']:.4f}")

    plt.figure(figsize=(9, 4))
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Val", ls="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir + "loss_curve.pdf", dpi=300)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.hist(mse_test[data.y_test == 0], bins=150, alpha=0.7, label="Normal", density=True)
    plt.hist(mse_test[data.y_test == 1], bins=150, alpha=0.7, label="Ataque", density=True)
    plt.axvline(threshold, color="black", ls="--", label=f"Threshold p=95")
    plt.legend()
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(output_dir + "mse_histogram.pdf", dpi=300)
    plt.close()

    fpr, tpr, _ = roc_curve(data.y_test, mse_test)
    fpr_iso, tpr_iso, _ = roc_curve(data.y_test, scores_iso)
    fpr_svm, tpr_svm, _ = roc_curve(data.y_test, scores_svm)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Autoencoder AUC={metrics_ae['auc_roc']:.3f}")
    plt.plot(fpr_iso, tpr_iso, ls="--", label=f"Isolation Forest AUC={metrics_iso['auc_roc']:.3f}")
    plt.plot(fpr_svm, tpr_svm, ls=":", label=f"One-Class SVM AUC={metrics_svm['auc_roc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir + "roc_curve.pdf", dpi=300)
    plt.close()

    cm = confusion_matrix(data.y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.tight_layout()
    plt.savefig(output_dir + "confusion_matrix.pdf", dpi=300)
    plt.close()

    sample = data.X_test_scaled[:1]
    start = time.perf_counter()
    for _ in range(LATENCY_RUNS):
        model.predict(sample, verbose=0)
    ms = (time.perf_counter() - start) / LATENCY_RUNS * 1000

    payload = {
        "dataset": "CICIDS2017",
        "mode": os.environ.get("RUN_MODE", "manual"),
        "use_sampling": use_sampling,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "output_activation": "linear",
        "train_samples": int(len(data.X_train_scaled)),
        "test_samples": int(len(data.X_test_scaled)),
        "f1": metrics_ae["f1"],
        "auc_roc": metrics_ae["auc_roc"],
        "auc_pr": metrics_ae["auc_pr"],
        "threshold": threshold,
        "latency_ms": ms,
        "latency_ms_per_sample": ms,
        "latency_context": (
            "CPU-only inference (Windows). Target <5ms assumes dedicated edge hardware."
        ),
        "params": model.count_params(),
        "size_mb": os.path.getsize(model_path) / (1024 * 1024),
        "threshold_analysis": {str(k): v for k, v in results_threshold.items()},
        "models": {
            "Isolation Forest": metrics_iso,
            "One-Class SVM": metrics_svm,
            "Autoencoder (proposto)": metrics_ae,
        },
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "paths": {"output_dir": output_dir, "model": model_path},
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Latência: {ms:.3f} ms")
    print(f"Modelo:   {model_path}")
    print(f"Figuras:  {output_dir}")
    print(f"Métricas: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
