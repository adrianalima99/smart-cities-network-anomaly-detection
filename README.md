# Detecção de Anomalias em Redes com Autoencoder — Smart Cities

Pipeline reproduzível de **detecção de intrusões não-supervisionada** em tráfego de rede, usando um **Autoencoder (LAUDS)** treinado exclusivamente com fluxos normais e avaliado em ataques reais do dataset **CICIDS2017**.

**Fonte de verdade experimental:** [`notebooks/fase1_cicids2017.ipynb`](notebooks/fase1_cicids2017.ipynb)  
Os módulos Python e o CLI espelham o que foi consolidado nesse notebook.

Desenvolvido como entrega da disciplina de Redes de Computadores e base experimental para artigo científico sobre segurança cibernética em infraestruturas de **Smart Cities**.

---

## Sumário

- [Visão geral](#visão-geral)
- [Abordagem metodológica](#abordagem-metodológica)
- [Arquitetura do modelo](#arquitetura-do-modelo)
- [Resultados](#resultados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Pré-requisitos](#pré-requisitos)
- [Instalação](#instalação)
- [Como executar](#como-executar)
- [Artefatos gerados](#artefatos-gerados)
- [Documentação complementar](#documentação-complementar)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)
- [Referências](#referências)

---

## Visão geral

Redes urbanas e infraestruturas críticas de Smart Cities dependem de tráfego de rede confiável. Este projeto implementa um **sistema de detecção de anomalias (IDS)** capaz de identificar tráfego malicioso sem utilizar rótulos de ataque durante o treinamento.

O modelo aprende a reconstruir apenas padrões de tráfego **normal**. Na inferência, fluxos com **erro de reconstrução elevado** (MSE) são classificados como **anomalia**.

```
Tráfego de rede (78 features CICFlowMeter)
        │
        ▼
   Pré-processamento + StandardScaler (fit no treino)
        │
        ▼
   LAUDS sem BatchNorm (treino: Monday / BENIGN apenas)
        │
        ▼
   MSE de reconstrução por fluxo
        │
        ▼
   Threshold = percentil 95 do MSE de validação
        │
        ▼
   Normal (0)  |  Anomalia (1)
```

| Item | Detalhe |
|---|---|
| **Paradigma** | Detecção de anomalias **não-supervisionada** |
| **Dataset** | [CICIDS2017](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) |
| **Features** | 78 numéricas (CICFlowMeter) |
| **Treino** | `Monday-WorkingHours.pcap_ISCX.csv` — apenas label `BENIGN` |
| **Teste** | `Friday-WorkingHours.pcap_ISCX.csv` — BENIGN + Bot + PortScan + DDoS |
| **Modelo final** | LAUDS **sem BatchNorm** — 78→32→16→**16**→16→32→78 |
| **Modelo preliminar** | Mesma topologia **com** BatchNorm (instável entre seeds — ablação) |
| **Saída** | Ativação **linear** (compatível com `StandardScaler`) |
| **Baselines** | Isolation Forest, OCSVM amostrado, OCSVM justo (Nystroem+SGD), AE vanilla |
| **Framework** | Python 3.12 · TensorFlow/Keras · scikit-learn · scipy |

---

## Abordagem metodológica

### Pré-processamento

1. Limpeza de colunas (strip, remoção de `inf` e colunas 100% NaN)
2. Treino filtrado para `Label == "BENIGN"`
3. Teste binário: `0` = normal, `1` = qualquer ataque
4. Alinhamento de colunas comuns entre treino e teste
5. Imputação de NaN com **mediana do treino** (sem data leakage)
6. Normalização com `StandardScaler` (fit no treino, transform no teste)

### Calibração do threshold

- Últimos 20% do treino usados como validação (`VAL_SPLIT = 0.2`)
- Threshold principal: **percentil 95** do MSE na validação (fixado *a priori*)
- Análise adicional nos percentis 90, 95 e 99 (post-hoc; não escolhe o modelo)

### Achado da ablação (BatchNorm)

A versão com BatchNorm apresentou **convergência bimodal** entre seeds (F1 alto ou colapso). Remover o BN estabilizou o treinamento e definiu a **arquitetura final proposta**. Resultados de artigo usam **10 seeds** + Wilcoxon.

---

## Arquitetura do modelo

### Final proposta — LAUDS sem BatchNorm (`build_lauds_no_bn`)

```
Input (78)
    │
Dense(32, ReLU)
    │
Dense(16, ReLU)
    │
Dense(16, ReLU)          ← espaço latente (LATENT_DIM=16)
    │
Dense(16, ReLU)
    │
Dense(32, ReLU)
    │
Dense(78, linear)        ← reconstrução
```

| Parâmetro | Valor |
|---|---|
| Loss | MSE |
| Optimizer | Adam |
| Batch size | 256 |
| Épocas máximas | 100 |
| Early stopping | `patience=10`, `start_from_epoch=15` |
| Parâmetros | **6.718** |
| Modelo salvo | `models/lauds_no_bn.keras` |

### Preliminar (ablation) — com BatchNorm (`build_autoencoder`)

Mesma topologia + BN no encoder · **6.910** params · `models/autoencoder_cicids.keras`

### Baseline DL — vanilla (`build_vanilla_autoencoder`)

`78 → 64 → 32 → 64 → 78` · **14.318** params · `models/autoencoder_vanilla.keras`

---

## Resultados

Referência do notebook (dataset completo, multi-seed, arquitetura final):

| Modelo | F1 (média ± dp) | AUC-ROC (média ± dp) |
|---|---|---|
| **LAUDS sem BatchNorm (final)** | **0,827 ± 0,021** | **0,878 ± 0,006** |
| Autoencoder vanilla | ~0,835 ± 0,018 | — |
| One-Class SVM (justo) | ~0,392 ± 0,001 | — |
| Isolation Forest | ~0,161 ± 0,080 | — |
| LAUDS com BN (preliminar) | instável / bimodal | — |

Números detalhados: [`docs/RESULTADOS_FASE1_ARTIGO.md`](docs/RESULTADOS_FASE1_ARTIGO.md) e `resultados/<timestamp>/results_*.json`.

> O teste rápido (`run_teste_rapido.py`) valida o pipeline, mas **não** produz métricas finais.

---

## Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── config.py                      # Hiperparâmetros, SEEDS, paths dos 3 modelos
├── run_session.py                 # Cria resultados/YYYY-MM-DD_HH-MM-SS/
├── autoencoder_utils.py           # LAUDS+BN, LAUDS-sem-BN, vanilla
├── cicids_preprocessing.py
├── evaluation.py                  # MSE, threshold, IF, OCSVM justo/amostrado, latência
├── training_utils.py              # Callbacks, treino e avaliação AE
├── scripts/
│   ├── prepare_data.py
│   ├── run_fase1.py               # Pipeline completo (= notebook)
│   ├── run_teste_rapido.py
│   └── run_teste_completo.py
├── notebooks/
│   └── fase1_cicids2017.ipynb     # ★ Fonte de verdade
├── models/                        # Pesos canônicos (.keras)
├── resultados/                    # Uma subpasta datada por execução
│   └── YYYY-MM-DD_HH-MM-SS/
├── docs/
│   ├── DOCUMENTACAO_COMPLETA.md
│   ├── GUIA_EXECUCAO.md
│   └── RESULTADOS_FASE1_ARTIGO.md
└── data/cicids2017/               # CSVs (não versionados)
```

---

## Pré-requisitos

| Item | Requisito |
|---|---|
| Python | 3.10, 3.11 ou **3.12** |
| RAM | 8 GB mínimo (16 GB recomendado) |
| SO | Windows 10/11 (testado) |
| GPU | Não necessária — TensorFlow ≥ 2.11 no Windows nativo roda em CPU |

---

## Instalação

```powershell
git clone https://github.com/adrianalima99/smart-cities-network-anomaly-detection.git
cd smart-cities-network-anomaly-detection

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Coloque os CSVs em `data/cicids2017/` (mínimo: **Monday** e **Friday**). Ver [`data/README.md`](data/README.md).

---

## Como executar

### Notebook (recomendado para o artigo)

```powershell
jupyter notebook notebooks\fase1_cicids2017.ipynb
```

**Kernel → Restart & Run All.** Cria uma pasta nova em `resultados/YYYY-MM-DD_HH-MM-SS/` e atualiza `models/`.

### CLI — teste rápido (~1 min)

```powershell
python scripts\run_teste_rapido.py
```

### CLI — teste completo

```powershell
python scripts\run_teste_completo.py
```

Cada run cria `resultados/YYYY-MM-DD_HH-MM-SS/` (não sobrescreve runs anteriores).

Multi-seed no CLI (opcional, caro):

```powershell
$env:RUN_MULTISEED="1"; python scripts\run_teste_completo.py
```

---

## Artefatos gerados

**Por execução** em `resultados/<timestamp>/`:

| Arquivo | Descrição |
|---|---|
| `run_info.json` | Metadados da execução |
| `results_fase1.json` | Métricas consolidadas + `fase2_*` |
| `results_multiseed.json` | 10 seeds × 5 modelos (se ativado) |
| `table2_full_comparison.csv` | Comparação completa |
| `*_final.pdf` | Figuras da arquitetura final |
| `bimodal_f1_ablation.pdf` | Diagnóstico de bimodalidade |

**Modelos canônicos** em `models/` (última execução oficial):

| Arquivo | Descrição |
|---|---|
| `lauds_no_bn.keras` | **Modelo final** (sem BN) |
| `autoencoder_cicids.keras` | Preliminar (com BN) |
| `autoencoder_vanilla.keras` | Baseline DL |

---

## Documentação complementar

| Documento | Conteúdo |
|---|---|
| [`docs/DOCUMENTACAO_COMPLETA.md`](docs/DOCUMENTACAO_COMPLETA.md) | Histórico e textos para o artigo |
| [`docs/GUIA_EXECUCAO.md`](docs/GUIA_EXECUCAO.md) | Comandos e troubleshooting |
| [`docs/RESULTADOS_FASE1_ARTIGO.md`](docs/RESULTADOS_FASE1_ARTIGO.md) | Números de referência |
| [`data/README.md`](data/README.md) | Download dos CSVs |

**Ordem sugerida:** `README` → notebook → `config.py` / `autoencoder_utils.py` → `scripts/run_fase1.py`

---

## Limitações

| Tópico | Observação |
|---|---|
| **Domínio** | CICIDS2017 é tráfego corporativo/laboratorial, não IoT |
| **GPU** | Execução em CPU no Windows nativo |
| **Latência** | Dezenas de ms/amostra em CPU; meta < 5 ms assume hardware edge |
| **Threshold** | Percentil 95 é heurística a priori |
| **Reprodutibilidade TF** | Requer `enable_op_determinism()` + multi-seed |

---

## Próximos passos

**Fase 2 (planejada):** repetir a mesma metodologia no dataset **ToN-IoT**, em domínio IoT, com treino independente (sem transfer learning).

---

## Referências

- I. Sharafaldin et al., *Toward generating a new intrusion detection dataset*, ICISSP, 2018 — CICIDS2017
- F. T. Liu et al., *Isolation forest*, IEEE ICDM, 2008
- B. Schölkopf et al., *Estimating the support of a high-dimensional distribution*, Neural Computation, 2000
- Dataset: [CICIDS2017 — Kaggle](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)

Lista completa em [`docs/DOCUMENTACAO_COMPLETA.md`](docs/DOCUMENTACAO_COMPLETA.md#17-referências).

---

## Licença

Projeto acadêmico. Consulte a instituição de ensino para termos de uso. O dataset CICIDS2017 possui licença própria — ver [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/index.html).
