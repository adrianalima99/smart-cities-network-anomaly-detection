# Resultados — Fase 1 (CICIDS2017)

**Fonte de verdade:** `notebooks/fase1_cicids2017.ipynb`  
**Arquitetura final proposta:** LAUDS **sem BatchNorm** (`models/lauds_no_bn.keras`)  
**Threshold operacional:** percentil 95 (`config.py` → `PERCENTILE = 95`)  
**Artefatos:** `resultados/<timestamp>/` (referência migrada: `resultados/2026-07-09_notebook/`)

---

## Checklist de cobertura

| # | Item | Status | Fonte |
|---|---|---|---|
| 1 | Métricas LAUDS final (sem BN) | ✅ | `results_fase1.json` → `fase2_arquitetura_final` |
| 2 | Baselines (IF, OCSVM amostrado/justo, vanilla) | ✅ | `table2_full_comparison.csv` |
| 3 | Threshold 90/95/99 (arquitetura final) | ✅ | `table5_threshold_sensitivity_final.csv` |
| 4 | Multi-seed (10 seeds) + Wilcoxon | ✅ | `results_multiseed.json` |
| 5 | Ablação BatchNorm / bimodalidade | ✅ | `bimodal_f1_ablation.pdf` |
| 6 | Custo (params, MB, latência) | ✅ | `table_cost_final.csv` |
| 7 | Figuras finais | ✅ | `*_final.pdf` |

---

## 1. Arquitetura final — LAUDS sem BatchNorm (multi-seed)

Referência multi-seed (10 seeds: `config.SEEDS`):

| Métrica | Valor |
|---|---|
| **F1-Score** | **0,8266 ± 0,0210** |
| **AUC-ROC** | **0,8780 ± 0,0063** |

Instância oficial (seed=42) usada para custo/threshold/figuras — ver `fase2_arquitetura_final.metrics_instancia_oficial` no JSON.

### Arquitetura camada a camada

| Nome | Tipo | Output | Params | Ativação |
|---|---|---|---|---|
| input | InputLayer | (None, 78) | 0 | — |
| enc_dense_1 | Dense | (None, 32) | 2528 | relu |
| enc_dense_2 | Dense | (None, 16) | 528 | relu |
| latent | Dense | (None, 16) | 272 | relu |
| dec_dense_1 | Dense | (None, 16) | 272 | relu |
| dec_dense_2 | Dense | (None, 32) | 544 | relu |
| output | Dense | (None, 78) | 2574 | linear |
| **Total** | | | **6718** | |

---

## 2. Modelo preliminar — LAUDS com BatchNorm (ablation)

Mantido para comparação. Apresenta **convergência bimodal** entre seeds (não usar como resultado principal do artigo).

| Métrica (seed 42, run histórico) | Valor |
|---|---|
| Precision | 0,7713 |
| Recall | 0,8566 |
| F1-Score | 0,8117 |
| AUC-ROC | 0,8587 |
| Params | 6910 |

Multi-seed: F1 oscila entre ~0,50 e ~0,84 (bimodal). Ver `bimodal_f1_ablation.pdf`.

---

## 3. Baselines (mesmo protocolo)

| Modelo | Papel |
|---|---|
| Isolation Forest | Baseline clássico (`contamination=0.05`) |
| One-Class SVM amostrado (10k) | Baseline original (limitação O(n²)) |
| One-Class SVM justo (Nystroem 500 + SGD) | Baseline justo, treino completo |
| Autoencoder vanilla (64-32-64) | Baseline DL genérico |

Valores exatos: `resultados/<timestamp>/table2_full_comparison.csv` e `table_multiseed_summary.csv`.

---

## 4. Dataset

| Campo | Valor |
|---|---|
| Treino (Monday, só BENIGN) | 529 918 |
| Teste (Friday, total) | 703 245 |
| Normais no teste | 414 322 |
| Ataques no teste | 288 923 |
| Bot / DDoS / PortScan | 1 966 / 128 027 / 158 930 |

---

## 5. Threshold (arquitetura final)

Protocolo: percentil do MSE na validação (tráfego normal). **p=95** fixado a priori; 90/95/99 são análise post-hoc.

Ver `table5_threshold_sensitivity_final.csv`.

---

## 6. Custo computacional

Medição: `LATENCY_RUNS=1000`, batch=1, CPU Windows.

| Modelo | Params | Tamanho (MB) |
|---|---|---|
| LAUDS sem BN (final) | 6 718 | ~0,12 |
| LAUDS com BN | 6 910 | ~0,13 |
| Vanilla | 14 318 | ~0,20 |

Latências em `table_cost_final.csv` / `results_fase1.json`.

---

## 7. Referências no repositório

| Artefato | Caminho |
|---|---|
| Notebook (SoT) | `notebooks/fase1_cicids2017.ipynb` |
| JSON consolidado | `resultados/<timestamp>/results_fase1.json` |
| Multi-seed | `resultados/<timestamp>/results_multiseed.json` |
| Modelo final | `models/lauds_no_bn.keras` |
| Hiperparâmetros | `config.py` |
| Builders | `autoencoder_utils.py` |
| Pipeline CLI | `scripts/run_fase1.py` |
