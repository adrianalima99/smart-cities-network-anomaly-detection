"""Pipeline completo da Fase 1 (CICIDS2017) — alinhado ao notebook.

Fonte de verdade: notebooks/fase1_cicids2017.ipynb

Arquitetura final proposta: LAUDS sem BatchNorm.
O LAUDS com BN permanece como modelo preliminar / ablação.

Env vars úteis:
  OUTPUT_DIR / OUTPUT_FASE1, MODEL_CICIDS, MODEL_NO_BN, MODEL_VANILLA, RESULTS_FASE1
  EPOCHS, USE_SAMPLING, LATENT_DIM, RUN_MODE
  RUN_MULTISEED=1  → executa loop multi-seed (caro; padrão do artigo)

Cada execução grava em resultados/YYYY-MM-DD_HH-MM-SS/ (via run_session).
"""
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
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, roc_curve  # noqa: E402

from autoencoder_utils import (  # noqa: E402
    build_autoencoder,
    build_lauds_no_bn,
    build_vanilla_autoencoder,
)
from cicids_preprocessing import load_cicids  # noqa: E402
from config import (  # noqa: E402
    BIMODAL_GAP_THRESHOLD,
    CONTAMINATION,
    EPOCHS,
    LATENT_DIM,
    MODEL_CICIDS,
    MODEL_NO_BN,
    MODEL_VANILLA,
    OCSVM_SAMPLE,
    OUTPUT_DIR,
    PERCENTILE,
    RESULTS_FASE1,
    RESULTS_MULTISEED,
    SEED,
    SEEDS,
    TEST_SAMPLE_N,
    TRAIN_SAMPLE_N,
    USE_SAMPLING,
    VANILLA_LATENT_DIM,
)
from run_session import activate_session, create_run_session  # noqa: E402
from evaluation import (  # noqa: E402
    evaluate_model,
    evaluate_thresholds,
    fit_isolation_forest,
    fit_ocsvm_fair,
    fit_ocsvm_sampled,
    measure_latency,
    predict_isolation_forest,
    predict_ocsvm,
    predict_ocsvm_fair,
)
from training_utils import evaluate_ae_mse, train_autoencoder, val_split_tail  # noqa: E402


def _path(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _save_fig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def _plot_loss(history, title: str, path: str) -> None:
    plt.figure(figsize=(9, 4))
    plt.plot(history.history["loss"], label="Train Loss", color="steelblue", lw=2)
    plt.plot(history.history["val_loss"], label="Val Loss", color="orange", lw=2, ls="--")
    plt.xlabel("Época")
    plt.ylabel("MSE Loss")
    plt.title(title, fontweight="bold")
    plt.legend()
    _save_fig(path)


def _plot_mse_hist(mse_test, y_test, threshold, title: str, path: str) -> None:
    y = np.asarray(y_test).ravel()
    plt.figure(figsize=(11, 5))
    plt.hist(mse_test[y == 0], bins=150, alpha=0.7, label="Normal", density=True)
    plt.hist(mse_test[y == 1], bins=150, alpha=0.7, label="Ataque", density=True)
    plt.axvline(threshold, color="black", ls="--", label=f"Threshold p={PERCENTILE}")
    plt.legend()
    plt.yscale("log")
    plt.title(title, fontweight="bold")
    _save_fig(path)


def _plot_roc(curves: list[tuple[str, np.ndarray, np.ndarray, float]], path: str) -> None:
    plt.figure(figsize=(7, 6))
    for label, fpr, tpr, auc in curves:
        plt.plot(fpr, tpr, label=f"{label} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("Curva ROC — comparação de modelos", fontweight="bold")
    plt.legend()
    _save_fig(path)


def _plot_cm(y_test, y_pred, title: str, path: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title, fontweight="bold")
    _save_fig(path)


def _run_multiseed(x_train, x_test, y_test, output_dir: str, results_multiseed_path: str) -> dict:
    from scipy.stats import wilcoxon

    tf.config.experimental.enable_op_determinism()
    y = np.asarray(y_test).ravel()
    results: dict[str, list] = {
        "LAUDS": [],
        "Isolation Forest": [],
        "One-Class SVM (justo)": [],
        "Autoencoder Vanilla": [],
        "LAUDS sem BatchNorm": [],
    }

    for seed in SEEDS:
        print(f"=== Seed {seed} ===")
        tf.keras.utils.set_random_seed(seed)
        m = build_autoencoder(x_train.shape[1], LATENT_DIM, name=f"ae_seed{seed}")
        train_autoencoder(m, x_train, verbose=0)
        results["LAUDS"].append(evaluate_ae_mse(m, x_train, x_test, y)["metrics"])

        iso = fit_isolation_forest(x_train, seed=seed)
        y_iso, s_iso = predict_isolation_forest(iso, x_test)
        results["Isolation Forest"].append(evaluate_model(y, y_iso, s_iso))

        ny, sgd = fit_ocsvm_fair(x_train, seed=seed)
        y_fair, s_fair = predict_ocsvm_fair(ny, sgd, x_test)
        results["One-Class SVM (justo)"].append(evaluate_model(y, y_fair, s_fair))

        tf.keras.utils.set_random_seed(seed)
        van = build_vanilla_autoencoder(x_train.shape[1], VANILLA_LATENT_DIM, seed=seed)
        train_autoencoder(van, x_train, verbose=0)
        results["Autoencoder Vanilla"].append(
            evaluate_ae_mse(van, x_train, x_test, y)["metrics"]
        )

        tf.keras.utils.set_random_seed(seed)
        nobn = build_lauds_no_bn(
            x_train.shape[1], LATENT_DIM, seed=seed, name=f"lauds_no_bn_seed{seed}"
        )
        train_autoencoder(nobn, x_train, verbose=0)
        results["LAUDS sem BatchNorm"].append(
            evaluate_ae_mse(nobn, x_train, x_test, y)["metrics"]
        )

        print(
            f"  LAUDS F1={results['LAUDS'][-1]['f1']:.4f} | "
            f"Iso F1={results['Isolation Forest'][-1]['f1']:.4f} | "
            f"SVM F1={results['One-Class SVM (justo)'][-1]['f1']:.4f} | "
            f"Vanilla F1={results['Autoencoder Vanilla'][-1]['f1']:.4f} | "
            f"NoBN F1={results['LAUDS sem BatchNorm'][-1]['f1']:.4f}"
        )

    rows = []
    for name, runs in results.items():
        f1s = [r["f1"] for r in runs]
        aucs = [r["auc_roc"] for r in runs]
        rows.append(
            {
                "Modelo": name,
                "F1 (media +/- dp)": f"{np.mean(f1s):.4f} +/- {np.std(f1s):.4f}",
                "AUC-ROC (media +/- dp)": f"{np.mean(aucs):.4f} +/- {np.std(aucs):.4f}",
            }
        )
    pd.DataFrame(rows).to_csv(output_dir + "table_multiseed_summary.csv", index=False)

    print("\nDiagnóstico de bimodalidade:")
    for name, runs in results.items():
        f1_sorted = sorted(r["f1"] for r in runs)
        gaps = [f1_sorted[i + 1] - f1_sorted[i] for i in range(len(f1_sorted) - 1)]
        max_gap = max(gaps) if gaps else 0.0
        flag = " <-- BIMODAL" if max_gap > BIMODAL_GAP_THRESHOLD else ""
        print(f"  {name:<25s} maior salto = {max_gap:.4f}{flag}")

    print("\nWilcoxon (LAUDS vs baselines):")
    lauds_f1 = [r["f1"] for r in results["LAUDS"]]
    for name in [
        "Isolation Forest",
        "One-Class SVM (justo)",
        "Autoencoder Vanilla",
        "LAUDS sem BatchNorm",
    ]:
        other = [r["f1"] for r in results[name]]
        try:
            _, p_value = wilcoxon(lauds_f1, other)
            sig = "significativo (p<0.05)" if p_value < 0.05 else "não significativo"
            print(f"  LAUDS vs {name}: p={p_value:.4f} ({sig})")
        except ValueError as exc:
            print(f"  LAUDS vs {name}: não calculável ({exc})")

    # Figura de bimodalidade
    plt.figure(figsize=(10, 5))
    for name, runs in results.items():
        f1_sorted = sorted(r["f1"] for r in runs)
        plt.plot(range(1, len(f1_sorted) + 1), f1_sorted, marker="o", label=name)
    plt.xlabel("Seed (F1 ordenado)")
    plt.ylabel("F1-Score")
    plt.title("Diagnóstico de bimodalidade (F1 ordenado por seed)", fontweight="bold")
    plt.legend()
    _save_fig(output_dir + "bimodal_f1_ablation.pdf")

    with open(results_multiseed_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return {
        model_name: {
            "f1_mean": float(np.mean([r["f1"] for r in runs])),
            "f1_std": float(np.std([r["f1"] for r in runs])),
            "auc_roc_mean": float(np.mean([r["auc_roc"] for r in runs])),
            "auc_roc_std": float(np.std([r["auc_roc"] for r in runs])),
            "seeds": SEEDS,
        }
        for model_name, runs in results.items()
    }


def main() -> int:
    # Se já houver sessão ativa (wrappers), usa; senão cria pasta datada nova
    if "RUN_DIR" not in os.environ:
        session = create_run_session(
            os.environ.get("RUN_MODE", "manual"),
            extra={"origem": "run_fase1.py"},
        )
        activate_session(session)

    output_dir = _path("OUTPUT_DIR", _path("OUTPUT_FASE1", OUTPUT_DIR))
    if not output_dir.endswith(("/", "\\")):
        output_dir += "/"
    model_bn_path = _path("MODEL_CICIDS", MODEL_CICIDS)
    model_no_bn_path = _path("MODEL_NO_BN", MODEL_NO_BN)
    model_vanilla_path = _path("MODEL_VANILLA", MODEL_VANILLA)
    results_path = _path("RESULTS_FASE1", RESULTS_FASE1)
    results_multiseed_path = _path("RESULTS_MULTISEED", RESULTS_MULTISEED)

    epochs = int(os.environ.get("EPOCHS", EPOCHS))
    use_sampling = os.environ.get("USE_SAMPLING", "1" if USE_SAMPLING else "0") == "1"
    run_multiseed = os.environ.get("RUN_MULTISEED", "0") == "1"
    latent_dim = int(os.environ.get("LATENT_DIM", LATENT_DIM))

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(Path(model_bn_path).parent, exist_ok=True)
    os.makedirs(Path(results_path).parent, exist_ok=True)

    print("=== FASE 1 — CICIDS2017 (pipeline alinhado ao notebook) ===")
    print(f"Saída: {output_dir}")
    print(f"Arquitetura final: LAUDS sem BatchNorm | Multi-seed: {run_multiseed}")

    data = load_cicids(
        train_sample=TRAIN_SAMPLE_N if use_sampling else None,
        test_sample=TEST_SAMPLE_N if use_sampling else None,
    )
    x_train = data.X_train_scaled
    x_test = data.X_test_scaled
    y_test = data.y_test.values
    x_val = val_split_tail(x_train)
    print(f"Treino: {x_train.shape} | Teste: {x_test.shape}")
    print(f"Amostragem: {'sim' if use_sampling else 'não'} | Épocas: {epochs} | Latente: {latent_dim}")

    # --- 1) LAUDS preliminar (com BN) ---
    print("\n>>> Treinando LAUDS preliminar (com BatchNorm)...")
    t0 = time.perf_counter()
    model_bn = build_autoencoder(data.input_dim, latent_dim, "autoencoder_cicids")
    history_bn = train_autoencoder(model_bn, x_train, epochs=epochs, verbose=1)
    train_time_lauds = time.perf_counter() - t0
    model_bn.save(model_bn_path)
    ev_bn = evaluate_ae_mse(model_bn, x_train, x_test, y_test)
    metrics_ae = ev_bn["metrics"]
    results_threshold = evaluate_thresholds(ev_bn["mse_test"], y_test, ev_bn["mse_val"])
    print(classification_report(y_test, ev_bn["y_pred"], target_names=["Normal", "Anomalia"]))
    print(f"LAUDS+BN — F1: {metrics_ae['f1']:.4f} | AUC-ROC: {metrics_ae['auc_roc']:.4f}")

    # --- 2) Isolation Forest ---
    print("\n>>> Isolation Forest...")
    t0 = time.perf_counter()
    iso = fit_isolation_forest(x_train, seed=SEED)
    train_time_iso = time.perf_counter() - t0
    y_iso, scores_iso = predict_isolation_forest(iso, x_test)
    metrics_iso = evaluate_model(y_test, y_iso, scores_iso)

    # --- 3) OCSVM amostrado ---
    print("\n>>> One-Class SVM amostrado...")
    t0 = time.perf_counter()
    ocsvm = fit_ocsvm_sampled(x_train, sample_n=OCSVM_SAMPLE, seed=SEED)
    train_time_ocsvm = time.perf_counter() - t0
    y_svm, scores_svm = predict_ocsvm(ocsvm, x_test)
    metrics_svm = evaluate_model(y_test, y_svm, scores_svm)

    # --- 4) OCSVM justo ---
    print("\n>>> One-Class SVM justo (Nystroem + SGD)...")
    t0 = time.perf_counter()
    nystroem, sgd_ocsvm = fit_ocsvm_fair(x_train, seed=SEED)
    train_time_svm_fair = time.perf_counter() - t0
    y_svm_fair, scores_svm_fair = predict_ocsvm_fair(nystroem, sgd_ocsvm, x_test)
    metrics_svm_fair = evaluate_model(y_test, y_svm_fair, scores_svm_fair)
    print(f"SVM justo — F1: {metrics_svm_fair['f1']:.4f} | AUC-ROC: {metrics_svm_fair['auc_roc']:.4f}")

    # --- 5) Vanilla AE ---
    print("\n>>> Autoencoder vanilla (baseline DL)...")
    t0 = time.perf_counter()
    vanilla = build_vanilla_autoencoder(data.input_dim, VANILLA_LATENT_DIM, seed=SEED)
    train_autoencoder(vanilla, x_train, epochs=epochs, verbose=0)
    train_time_vanilla = time.perf_counter() - t0
    vanilla.save(model_vanilla_path)
    ev_van = evaluate_ae_mse(vanilla, x_train, x_test, y_test)
    metrics_vanilla = ev_van["metrics"]
    print(f"Vanilla — F1: {metrics_vanilla['f1']:.4f} | AUC-ROC: {metrics_vanilla['auc_roc']:.4f}")

    # --- 6) LAUDS final (sem BN) ---
    print("\n>>> Treinando LAUDS final (sem BatchNorm)...")
    t0 = time.perf_counter()
    model_no_bn = build_lauds_no_bn(data.input_dim, latent_dim, seed=SEED, name="lauds_no_bn")
    history_no_bn = train_autoencoder(model_no_bn, x_train, epochs=epochs, verbose=0)
    train_time_no_bn = time.perf_counter() - t0
    model_no_bn.save(model_no_bn_path)
    ev_no_bn = evaluate_ae_mse(model_no_bn, x_train, x_test, y_test)
    metrics_no_bn = ev_no_bn["metrics"]
    results_threshold_no_bn = evaluate_thresholds(
        ev_no_bn["mse_test"], y_test, ev_no_bn["mse_val"]
    )
    print(
        f"LAUDS-sem-BN — F1: {metrics_no_bn['f1']:.4f} | "
        f"AUC-ROC: {metrics_no_bn['auc_roc']:.4f}"
    )

    # --- Table 2 ---
    table2 = pd.DataFrame(
        [
            {"Modelo": "Isolation Forest", **metrics_iso, "Treino (s)": train_time_iso},
            {
                "Modelo": "One-Class SVM (amostrado, 10k)",
                **metrics_svm,
                "Treino (s)": train_time_ocsvm,
            },
            {
                "Modelo": "One-Class SVM (justo, treino completo)",
                **metrics_svm_fair,
                "Treino (s)": train_time_svm_fair,
            },
            {
                "Modelo": "Autoencoder vanilla (baseline DL generico)",
                **metrics_vanilla,
                "Treino (s)": train_time_vanilla,
            },
            {
                "Modelo": "LAUDS com BN (preliminar)",
                **metrics_ae,
                "Treino (s)": train_time_lauds,
            },
            {
                "Modelo": "LAUDS sem BN (final proposto)",
                **metrics_no_bn,
                "Treino (s)": train_time_no_bn,
            },
        ]
    ).rename(columns={"auc_roc": "AUC-ROC", "auc_pr": "AUC-PR", "f1": "F1-Score"})
    table2.to_csv(output_dir + "table2_full_comparison.csv", index=False)

    # --- Figuras preliminares (BN) ---
    _plot_loss(history_bn, "Convergência — LAUDS preliminar (com BN)", output_dir + "loss_curve.pdf")
    _plot_mse_hist(
        ev_bn["mse_test"],
        y_test,
        ev_bn["threshold"],
        "MSE — LAUDS preliminar (com BN)",
        output_dir + "mse_histogram.pdf",
    )
    fpr, tpr, _ = roc_curve(y_test, ev_bn["mse_test"])
    fpr_iso, tpr_iso, _ = roc_curve(y_test, scores_iso)
    fpr_svm, tpr_svm, _ = roc_curve(y_test, scores_svm)
    _plot_roc(
        [
            ("LAUDS+BN", fpr, tpr, metrics_ae["auc_roc"]),
            ("Isolation Forest", fpr_iso, tpr_iso, metrics_iso["auc_roc"]),
            ("One-Class SVM", fpr_svm, tpr_svm, metrics_svm["auc_roc"]),
        ],
        output_dir + "roc_curve.pdf",
    )
    _plot_cm(y_test, ev_bn["y_pred"], "Matriz de confusão — LAUDS+BN", output_dir + "confusion_matrix.pdf")

    # --- Figuras finais (sem BN) ---
    _plot_loss(
        history_no_bn,
        "Convergência — LAUDS Final (sem BatchNorm)",
        output_dir + "loss_curve_final.pdf",
    )
    _plot_mse_hist(
        ev_no_bn["mse_test"],
        y_test,
        ev_no_bn["threshold"],
        "MSE — LAUDS Final (sem BatchNorm)",
        output_dir + "mse_histogram_final.pdf",
    )
    fpr_f, tpr_f, _ = roc_curve(y_test, ev_no_bn["mse_test"])
    fpr_fair, tpr_fair, _ = roc_curve(y_test, scores_svm_fair)
    fpr_van, tpr_van, _ = roc_curve(y_test, ev_van["mse_test"])
    _plot_roc(
        [
            ("LAUDS final (sem BN)", fpr_f, tpr_f, metrics_no_bn["auc_roc"]),
            ("Isolation Forest", fpr_iso, tpr_iso, metrics_iso["auc_roc"]),
            ("SVM justo", fpr_fair, tpr_fair, metrics_svm_fair["auc_roc"]),
            ("Vanilla AE", fpr_van, tpr_van, metrics_vanilla["auc_roc"]),
        ],
        output_dir + "roc_curve_final.pdf",
    )
    _plot_cm(
        y_test,
        ev_no_bn["y_pred"],
        "Matriz de confusão — LAUDS Final (sem BN)",
        output_dir + "confusion_matrix_final.pdf",
    )

    # --- Custo ---
    sample = x_test[:1]
    ms_ae = measure_latency(lambda s: model_bn.predict(s, verbose=0), sample)
    ms_iso = measure_latency(lambda s: iso.predict(s), sample)
    ms_svm = measure_latency(lambda s: ocsvm.predict(s), sample)
    ms_svm_fair = measure_latency(
        lambda s: sgd_ocsvm.predict(nystroem.transform(s)), sample
    )
    ms_vanilla = measure_latency(lambda s: vanilla.predict(s, verbose=0), sample)
    ms_no_bn = measure_latency(lambda s: model_no_bn.predict(s, verbose=0), sample)

    size_mb = os.path.getsize(model_bn_path) / (1024 * 1024)
    size_mb_no_bn = os.path.getsize(model_no_bn_path) / (1024 * 1024)
    size_mb_vanilla = os.path.getsize(model_vanilla_path) / (1024 * 1024)
    params_bn = int(model_bn.count_params())
    params_no_bn = int(model_no_bn.count_params())
    params_vanilla = int(vanilla.count_params())

    table_cost = pd.DataFrame(
        [
            {
                "Modelo": "Isolation Forest",
                "Parametros": "N/A",
                "Tamanho (MB)": "N/A",
                "Latencia (ms)": round(ms_iso, 3),
            },
            {
                "Modelo": "One-Class SVM (justo)",
                "Parametros": "N/A",
                "Tamanho (MB)": "N/A",
                "Latencia (ms)": round(ms_svm_fair, 3),
            },
            {
                "Modelo": "Autoencoder Vanilla",
                "Parametros": params_vanilla,
                "Tamanho (MB)": round(size_mb_vanilla, 3),
                "Latencia (ms)": round(ms_vanilla, 3),
            },
            {
                "Modelo": "LAUDS (com BN, preliminar)",
                "Parametros": params_bn,
                "Tamanho (MB)": round(size_mb, 3),
                "Latencia (ms)": round(ms_ae, 3),
            },
            {
                "Modelo": "LAUDS (sem BN, final)",
                "Parametros": params_no_bn,
                "Tamanho (MB)": round(size_mb_no_bn, 3),
                "Latencia (ms)": round(ms_no_bn, 3),
            },
        ]
    )
    table_cost.to_csv(output_dir + "table_cost_final.csv", index=False)

    pd.DataFrame(results_threshold_no_bn).T.to_csv(
        output_dir + "table5_threshold_sensitivity_final.csv"
    )

    # --- Multi-seed (opcional) ---
    multiseed_summary = None
    if run_multiseed:
        print("\n>>> Multi-seed (pode demorar bastante)...")
        multiseed_summary = _run_multiseed(
            x_train, x_test, y_test, output_dir, results_multiseed_path
        )
    else:
        print("\n>>> Multi-seed pulado (defina RUN_MULTISEED=1 para ativar).")

    # --- JSON consolidado ---
    payload = {
        "dataset": "CICIDS2017",
        "mode": os.environ.get("RUN_MODE", "manual"),
        "use_sampling": use_sampling,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "output_activation": "linear",
        "arquitetura_final": "LAUDS sem BatchNorm",
        "input_dim": int(data.input_dim),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "threshold": ev_bn["threshold"],
        "latency_ms_per_sample": ms_ae,
        "latency_context": (
            "CPU-only inference (Windows). Target <5ms assumes dedicated edge hardware."
        ),
        "latency_ms": {
            "autoencoder_bn": ms_ae,
            "lauds_no_bn": ms_no_bn,
            "vanilla": ms_vanilla,
            "isolation_forest": ms_iso,
            "ocsvm_sampled": ms_svm,
            "ocsvm_fair": ms_svm_fair,
        },
        "params": {"total": params_bn, "lauds_no_bn": params_no_bn, "vanilla": params_vanilla},
        "size_mb": size_mb,
        "edge_viable": size_mb < 1,
        "threshold_analysis": {str(k): v for k, v in results_threshold.items()},
        "models": {
            "Isolation Forest": metrics_iso,
            "One-Class SVM": metrics_svm,
            "One-Class SVM (justo)": metrics_svm_fair,
            "Autoencoder vanilla": metrics_vanilla,
            "Autoencoder (proposto, BN preliminar)": metrics_ae,
            "LAUDS sem BN (final)": metrics_no_bn,
        },
        "f1": metrics_no_bn["f1"],
        "auc_roc": metrics_no_bn["auc_roc"],
        "auc_pr": metrics_no_bn["auc_pr"],
        "fase2_ajustes": {
            "svm_fair": {"metrics": metrics_svm_fair, "train_time_s": train_time_svm_fair},
            "svm_sampled": {"metrics": metrics_svm, "train_time_s": train_time_ocsvm},
            "autoencoder_vanilla": {
                "metrics": metrics_vanilla,
                "params": params_vanilla,
                "train_time_s": train_time_vanilla,
            },
            "lauds_train_time_s": train_time_lauds,
            "isoforest_train_time_s": train_time_iso,
            "threshold_protocol": (
                f"Percentil p={PERCENTILE} fixado a priori, calibrado apenas com MSE "
                "de validação (tráfego normal). Tabela 90/95/99 é análise post-hoc."
            ),
            "multiseed": multiseed_summary,
        },
        "fase2_arquitetura_final": {
            "modelo": "LAUDS sem BatchNorm (arquitetura final proposta)",
            "seed_oficial": SEED,
            "params": params_no_bn,
            "size_mb": float(size_mb_no_bn),
            "latency_ms": float(ms_no_bn),
            "train_time_s": float(train_time_no_bn),
            "metrics_instancia_oficial": metrics_no_bn,
            "threshold_sensitivity": {
                str(k): v for k, v in results_threshold_no_bn.items()
            },
        },
        "fase2_vanilla_custo": {
            "params": params_vanilla,
            "size_mb": float(size_mb_vanilla),
            "latency_ms": float(ms_vanilla),
        },
        "paths": {
            "output_dir": output_dir,
            "model_bn": model_bn_path,
            "model_no_bn": model_no_bn_path,
            "model_vanilla": model_vanilla_path,
        },
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nLatência LAUDS-sem-BN: {ms_no_bn:.3f} ms")
    print(f"Modelos: {model_bn_path} | {model_no_bn_path} | {model_vanilla_path}")
    print(f"Figuras: {output_dir}")
    print(f"Métricas: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
