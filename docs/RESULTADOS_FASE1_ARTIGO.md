# Resultados — Fase 1 (CICIDS2017, teste completo)

**Execução de referência:** `outputs/teste_completo/2026-06-23_22-35-15/fase1/`  
**Arquivo de métricas:** `results_fase1.json`  
**Modo:** completo · **Amostragem:** não · **Épocas máximas configuradas:** 100  
**Threshold operacional adotado:** percentil 95 (`config.py` → `PERCENTILE = 95`)

---

## Checklist de cobertura

| # | Item solicitado | Status | Fonte |
|---|---|---|---|
| 1 | Métricas Autoencoder (Friday) | ✅ | `results_fase1.json` → `models["Autoencoder (proposto)"]` |
| 2 | Métricas baselines (IF + OCSVM) | ✅ | `results_fase1.json` → `models` |
| 3 | Análise de threshold (p90, p95, p99) | ✅ | `results_fase1.json` → `threshold_analysis` |
| 4 | Estatísticas do dataset | ✅ | `results_fase1.json` + contagem direta nos CSVs |
| 5 | Especificações do modelo | ✅ | `results_fase1.json` + `config.py` + modelo `.keras` |
| 6 | Métricas de treinamento | ✅ | Reexecução reprodutível (não persistida no JSON original) |
| 7 | Custo computacional | ✅ | `results_fase1.json` → `latency_ms_per_sample` |
| 8 | Arquitetura camada a camada | ✅ | `autoencoder_utils.py` + modelo salvo + contagem verificada |

> **Nota (seção 6):** o script `run_fase1.py` não grava histórico de treino em `results_fase1.json`. Os valores de épocas e loss foram obtidos por reexecução com a mesma configuração (`seed=42`, `EPOCHS=100`, EarlyStopping, etc.), consistente com `loss_curve.pdf` (eixo 0–100 épocas). Log disponível em `outputs/training_rerun.log`.

---

## 1. Métricas do Autoencoder (conjunto de teste Friday, threshold p=95)

| Métrica | Valor |
|---|---|
| **Precision** | 0.771311475409836 |
| **Recall** | 0.8565707818346064 |
| **F1-Score** | 0.811708427424182 |
| **AUC-ROC** | 0.8587024394373693 |

---

## 2. Métricas dos baselines (mesmo conjunto de teste Friday)

### Isolation Forest

| Métrica | Valor |
|---|---|
| **Precision** | 0.36464 |
| **Recall** | 0.07887914773140249 |
| **F1-Score** | 0.12970124323109186 |
| **AUC-ROC** | 0.6685346603073297 |

### One-Class SVM

| Métrica | Valor |
|---|---|
| **Precision** | 0.596763211272855 |
| **Recall** | 0.2881771267777228 |
| **F1-Score** | 0.388666896957362 |
| **AUC-ROC** | 0.6498698879831102 |

---

## 3. Análise de threshold (MSE de validação → percentis)

### Percentil 90

| Campo | Valor |
|---|---|
| **Threshold** | 0.029800405734224964 |
| **Precision** | 0.7019158895845372 |
| **Recall** | 0.9165383164372515 |
| **F1** | 0.794996615074701 |

### Percentil 95 *(threshold adotado)*

| Campo | Valor |
|---|---|
| **Threshold** | 0.06179921491757167 |
| **Precision** | 0.771311475409836 |
| **Recall** | 0.8565707818346064 |
| **F1** | 0.811708427424182 |

### Percentil 99

| Campo | Valor |
|---|---|
| **Threshold** | 0.28452928292914337 |
| **Precision** | 0.6662752541500451 |
| **Recall** | 0.28672691339907175 |
| **F1** | 0.40092048812004094 |

---

## 4. Dataset

| Campo | Valor |
|---|---|
| **Linhas de treino (Monday, só BENIGN)** | 529918 |
| **Linhas de teste (Friday, total)** | 703245 |
| **Linhas normais no teste (BENIGN)** | 414322 |
| **Linhas de ataque no teste** | 288923 |

### Tipos de ataque presentes no Friday (contagem)

| Tipo de ataque | Contagem |
|---|---|
| **Bot** | 1966 |
| **DDoS** | 128027 |
| **PortScan** | 158930 |

---

## 5. Modelo

| Campo | Valor |
|---|---|
| **Total de parâmetros (trainable)** | 6910 |
| **Tamanho do modelo salvo** | 0.1315593719482422 MB (137950 bytes) |
| **LATENT_DIM** | 16 |
| **Input dim (número de features)** | 78 |
| **Ativação da camada de saída** | linear |

---

## 6. Treinamento

| Campo | Valor |
|---|---|
| **Épocas executadas** | 100 |
| **EarlyStopping** | Configurado (`patience=10`, `start_from_epoch=15`, `restore_best_weights=True`) — **não interrompeu** antes do limite máximo |
| **Loss final de treino** | 0.06999395042657852 |
| **Loss final de validação** | 0.17762042582035065 |

---

## 7. Custo computacional

| Campo | Valor |
|---|---|
| **Latência de inferência** | 35.94440749997739 ms/amostra |
| **Throughput** | 27.82073956847471 amostras/segundo |

*Medição: 1000 predições de batch=1 em CPU (Windows), conforme `config.LATENCY_RUNS=1000`.*

---

## 8. Arquitetura completa (camada a camada)

| Nome da camada | Tipo | Output shape | Parâmetros | Ativação |
|---|---|---|---|---|
| input | InputLayer | (None, 78) | 0 | N/A |
| enc_dense_1 | Dense | (None, 32) | 2528 | relu |
| enc_bn_1 | BatchNormalization | (None, 32) | 128 | N/A |
| enc_dense_2 | Dense | (None, 16) | 528 | relu |
| enc_bn_2 | BatchNormalization | (None, 16) | 64 | N/A |
| latent | Dense | (None, 16) | 272 | relu |
| dec_dense_1 | Dense | (None, 16) | 272 | relu |
| dec_dense_2 | Dense | (None, 32) | 544 | relu |
| output | Dense | (None, 78) | 2574 | linear |
| **Total** | | | **6910** | |

---

## Referências no repositório

| Artefato | Caminho |
|---|---|
| Métricas JSON | `outputs/teste_completo/2026-06-23_22-35-15/fase1/results_fase1.json` |
| Modelo treinado | `outputs/teste_completo/2026-06-23_22-35-15/fase1/autoencoder_cicids.keras` |
| Curva de loss | `outputs/teste_completo/2026-06-23_22-35-15/fase1/loss_curve.pdf` |
| Log de reexecução (treino) | `outputs/training_rerun.log` |
| Hiperparâmetros | `config.py` |
| Arquitetura (código) | `autoencoder_utils.py` |
| Pré-processamento | `cicids_preprocessing.py` |
