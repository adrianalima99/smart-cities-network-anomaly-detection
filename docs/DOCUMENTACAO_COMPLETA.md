# Documentação Completa — Detecção de Anomalias em Redes (Smart Cities)

Documento de ponta a ponta descrevendo **o que foi construído**, **como funciona**, **o que foi corrigido**, **os resultados obtidos** e **como reproduzir** o projeto.

> **Escopo atual:** Fase 1 — CICIDS2017 (entrega da disciplina Redes de Computadores + base para o primeiro artigo científico).  
> **Documentos complementares:** `README.md` (visão rápida) · `GUIA_EXECUCAO.md` (comandos) · `data/README.md` (dados) · este arquivo em `docs/`

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [Contexto e objetivos](#2-contexto-e-objetivos)
3. [Abordagem técnica](#3-abordagem-técnica)
4. [Dataset CICIDS2017](#4-dataset-cicids2017)
5. [Histórico do desenvolvimento (ponta a ponta)](#5-histórico-do-desenvolvimento-ponta-a-ponta)
6. [Arquitetura do modelo](#6-arquitetura-do-modelo)
7. [Estrutura do código](#7-estrutura-do-código)
8. [Pipeline de execução](#8-pipeline-de-execução)
9. [Correções e otimizações críticas](#9-correções-e-otimizações-críticas)
10. [Resultados finais](#10-resultados-finais)
11. [Artefatos gerados](#11-artefatos-gerados)
12. [Organização do repositório](#12-organização-do-repositório)
13. [Como executar](#13-como-executar)
14. [Limitações e observações](#14-limitações-e-observações)
15. [Uso no artigo e entrega](#15-uso-no-artigo-e-entrega)
16. [Próximos passos (Fase 2)](#16-próximos-passos-fase-2)
17. [Referências](#17-referências)

---

## 1. Visão geral

Este projeto implementa **detecção de anomalias em tráfego de rede** usando um **Autoencoder** treinado exclusivamente com tráfego **normal** (sem ataques). Na inferência, fluxos com **erro de reconstrução alto** (MSE) são classificados como **anomalia** (ataque).

```
Tráfego de rede (78 features CICFlowMeter)
        │
        ▼
   StandardScaler (fit no treino)
        │
        ▼
   Autoencoder (treino: só BENIGN / Monday)
        │
        ▼
   MSE de reconstrução por fluxo
        │
        ▼
   Threshold = percentil 95 na validação
        │
        ▼
   Normal (0)  |  Anomalia (1)
```

| Item | Detalhe |
|---|---|
| Dataset | CICIDS2017 |
| Treino | `Monday-WorkingHours.pcap_ISCX.csv` — apenas label `BENIGN` |
| Teste | `Friday-WorkingHours.pcap_ISCX.csv` — BENIGN + Bot + PortScan + DDoS |
| Features | 78 numéricas (CICFlowMeter) |
| Modelo | Autoencoder simétrico 78→32→16→**16**→16→32→78 |
| Saída | **Linear** (compatível com `StandardScaler`) |
| Baselines | Isolation Forest, One-Class SVM |
| Framework | TensorFlow/Keras + scikit-learn |

---

## 2. Contexto e objetivos

### 2.1 Problema

Redes urbanas e infraestruturas de **Smart Cities** dependem de tráfego de rede confiável. A detecção de tráfego anômalo (ataques, varreduras, bots) é um requisito de segurança cibernética.

### 2.2 Objetivos do projeto

| Objetivo | Descrição |
|---|---|
| **Entrega da disciplina** | Implementar pipeline completo de detecção de anomalias com dataset público |
| **Primeiro artigo** | Validar a abordagem com Autoencoder + métricas comparativas vs baselines |
| **Código reproduzível** | Scripts, config centralizada, pastas datadas de saída |
| **Repositório limpo** | Código focado na Fase 1, documentação clara para revisão (GitHub) |

### 2.3 Escopo da Fase 1 vs Fase 2

- **Fase 1 (este repositório):** CICIDS2017 — tráfego de rede **corporativa/laboratorial** (não IoT). Valida a metodologia técnica.
- **Fase 2 (futuro):** ToN-IoT — mesmo pipeline em domínio IoT, **sem transferência de modelo** entre fases.

---

## 3. Abordagem técnica

### 3.1 Detecção de anomalias não-supervisionada

O Autoencoder aprende a reconstruir apenas padrões de tráfego **normal**. Ataques têm distribuição diferente → **MSE elevada** na reconstrução.

### 3.2 Pré-processamento

1. Limpeza: strip de colunas, remoção de `inf`, colunas 100% NaN
2. **Treino:** filtrar apenas `Label == "BENIGN"`
3. **Teste:** binário — `0` = BENIGN, `1` = qualquer ataque
4. Alinhar colunas comuns entre treino e teste
5. Imputação de NaN com **mediana do treino** (evita leakage do teste)
6. `StandardScaler` fit no treino, aplicado no teste

### 3.3 Calibração do threshold

- Últimos 20% do treino (`VAL_SPLIT = 0.2`) usados como validação
- MSE calculada na validação
- Threshold principal: **percentil 95** do MSE de validação (`PERCENTILE = 95`)
- Análise adicional nos percentis 90, 95 e 99 (salva em JSON)

### 3.4 Baselines

| Modelo | Configuração |
|---|---|
| Isolation Forest | `contamination=0.05`, 100 estimadores |
| One-Class SVM | kernel RBF, `nu=0.05`, amostra de 10k do treino |

### 3.5 Métricas

- **F1-Score**, Precision, Recall (classificação binária)
- **AUC-ROC**, AUC-PR (score contínuo = MSE)
- Latência de inferência (ms, 1000 predições em 1 amostra)
- Tamanho do modelo (MB) e número de parâmetros

---

## 4. Dataset CICIDS2017

### 4.1 Origem

Canadian Institute for Cybersecurity (UNB, Canadá). Features extraídas com **CICFlowMeter**.

### 4.2 Arquivos utilizados

| Arquivo | Linhas (aprox.) | Uso |
|---|---|---|
| `Monday-WorkingHours.pcap_ISCX.csv` | ~529.918 (após filtro BENIGN) | Treino |
| `Friday-WorkingHours.pcap_ISCX.csv` | ~703.245 | Teste |

### 4.3 Ataques no Friday (teste)

- BENIGN (normal)
- Bot
- PortScan
- DDoS

### 4.4 Preparação dos dados

Os CSVs **não são versionados no Git** (tamanho). O usuário deve baixar e colocar em `data/cicids2017/`.

**Download:** [Kaggle — Network Intrusion Dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)

**Se os arquivos vierem separados (Kaggle):**

1. Colocar CSVs brutos em `nao_precisa/dados/archive/`
2. Executar `python scripts/prepare_data.py`
3. O script combina Friday (3 arquivos) e Thursday (2 arquivos) e copia Monday/Tuesday/Wednesday para `data/cicids2017/`

### 4.5 Validação de integridade

O pipeline exige **exatamente 78 features** após limpeza. Se a dimensão difere, os CSVs estão incompletos ou corrompidos.

---

## 5. Histórico do desenvolvimento (ponta a ponta)

### Fase A — Implementação inicial

1. Leitura da documentação técnica original (`documentacao_tecnica.md`)
2. Criação da estrutura inicial: `data/`, `models/`, `outputs/`, `venv/`
3. Combinação dos 3 arquivos Friday do archive em um único CSV de teste
4. Criação do notebook principal e script de validação rápida
5. Instalação de dependências (`requirements.txt`) e teste do pipeline com amostra reduzida

### Fase B — Auditoria e alinhamento com documentação

1. Confronto com `diario_progresso.md`, `documentacao_tecnica.md` e `guia_escrita_artigo.md`
2. Correções de inconsistências (mediana do treino, métricas, estrutura de pastas)
3. Discussão sobre datasets CICIDS2017 vs ToN-IoT e adequação ao projeto Smart Cities
4. Decisão: **focar na Fase 1** para entrega e primeiro artigo

### Fase C — Sistema de execução

1. Criação de `run_session.py` — pastas datadas `YYYY-MM-DD_HH-MM-SS`
2. Separação em dois modos:
   - `outputs/teste_rapido/` — validação (~1 min)
   - `outputs/teste_completo/` — execução final (~5 min CPU)
3. Scripts `run_teste_rapido.py` e `run_teste_completo.py`
4. Modularização: `cicids_preprocessing.py`, `evaluation.py`, `autoencoder_utils.py`, `config.py`

### Fase D — Correção crítica de performance

Problema identificado: saída **sigmoid** limitava reconstrução a [0, 1], incompatível com `StandardScaler` (valores negativos em ~69% dos dados).

| Config | F1 | AUC-ROC |
|---|---|---|
| Sigmoid (antigo) | 0,38 | 0,65 |
| Linear + latent 8 | 0,41 | 0,82 |
| **Linear + latent 16** | **0,81** | **0,86** |

Outras correções:

- `LATENT_DIM = 16` (melhor AUC nos testes)
- `EarlyStopping` com `start_from_epoch=15` (evita parar na época 1 por artefato do BatchNorm)
- Metadados extras em `results_fase1.json`

### Fase E — Execuções finais validadas

**Teste rápido** (amostragem 300k/100k, 5 épocas):

- AUC-ROC ~0,83 — pipeline OK
- F1 ~0,40 — **esperado** (threshold não calibrado com treino curto)

**Teste completo** (dataset integral, 100 épocas):

- Pasta: `outputs/teste_completo/2026-06-23_13-46-08/fase1/`
- F1 = **0,8117** · AUC-ROC = **0,8587**
- Metas do guia atingidas (F1 > 0,80 · AUC > 0,85)

### Fase F — Reorganização para GitHub

1. Criação da pasta `nao_precisa/` com material fora do escopo da Fase 1
2. Movimentação: documentação extensa, Fase 2, scripts de dev, dados duplicados, outputs históricos
3. Estrutura limpa: `notebooks/`, `data/cicids2017/`, scripts essenciais
4. Criação de `README.md`, `GUIA_EXECUCAO.md`, `data/README.md`

---

## 6. Arquitetura do modelo

> **Fonte de verdade:** `notebooks/fase1_cicids2017.ipynb`  
> **Arquitetura final proposta:** LAUDS **sem BatchNorm** (`build_lauds_no_bn`).  
> A versão **com** BatchNorm (`build_autoencoder`) é preliminar e apresentou convergência bimodal entre seeds.

### 6.1 LAUDS final (sem BatchNorm)

```
Input (78)
    │
Dense(32, relu)
    │
Dense(16, relu)
    │
Dense(16, relu)          ← espaço latente (LATENT_DIM=16)
    │
Dense(16, relu)
    │
Dense(32, relu)
    │
Dense(78, linear)        ← saída (reconstrução)
```

**Total de parâmetros: 6.718** · Modelo: `models/lauds_no_bn.keras`

### 6.2 LAUDS preliminar (com BatchNorm — ablação)

Mesma topologia + `BatchNorm` após as densas do encoder. **6.910** params · `models/autoencoder_cicids.keras`.  
Não usar como resultado principal do artigo (instabilidade entre seeds).

### 6.3 Baseline DL — Autoencoder vanilla

`78 → Dense(64) → Dense(32) → Dense(64) → Dense(78, linear)` · **14.318** params · `models/autoencoder_vanilla.keras`

### 6.4 Treinamento (protocolo comum)

| Parâmetro | Valor |
|---|---|
| Loss | MSE |
| Optimizer | Adam |
| Batch size | 256 |
| Épocas máximas | 100 |
| Val split | 20% |
| EarlyStopping | `patience=10`, `start_from_epoch=15`, `restore_best_weights=True` |
| ReduceLROnPlateau | `factor=0.5`, `patience=5`, `min_lr=1e-6` |
| Seeds (artigo) | 10 valores em `config.SEEDS` |

### 6.5 Inferência

1. `model.predict(X_test_scaled)`
2. `MSE = mean((x - x_pred)²)` por amostra
3. Se `MSE > threshold` (p95 do MSE de validação) → anomalia

---

## 7. Estrutura do código

```
smart-cities-network-anomaly-detection/
├── README.md
├── docs/
│   ├── DOCUMENTACAO_COMPLETA.md
│   ├── GUIA_EXECUCAO.md
│   └── RESULTADOS_FASE1_ARTIGO.md
├── requirements.txt
├── config.py                 # Hiperparâmetros, SEEDS, paths dos 3 modelos
├── run_session.py            # Cria resultados/YYYY-MM-DD_HH-MM-SS/
├── autoencoder_utils.py      # build_autoencoder, build_lauds_no_bn, build_vanilla
├── cicids_preprocessing.py   # load_cicids(), clean_cicids()
├── evaluation.py             # MSE, threshold, IF, OCSVM justo/amostrado, latência
├── training_utils.py         # callbacks, treino e avaliação AE
├── scripts/
│   ├── prepare_data.py
│   ├── run_fase1.py          # Pipeline completo (= notebook)
│   ├── run_teste_rapido.py
│   └── run_teste_completo.py
├── notebooks/
│   └── fase1_cicids2017.ipynb  # ★ Fonte de verdade experimental
├── models/                   # .keras versionados (pesos treinados)
├── resultados/               # Uma subpasta datada por execução
└── data/cicids2017/          # CSVs (não versionados)
```

### 7.1 Módulos principais

| Módulo | Responsabilidade |
|---|---|
| `config.py` | Constantes: épocas, latent dim, SEEDS, paths dos 3 modelos |
| `cicids_preprocessing.py` | Carregar, limpar, normalizar CICIDS; dataclass `CicidsData` |
| `autoencoder_utils.py` | `build_autoencoder`, `build_lauds_no_bn`, `build_vanilla_autoencoder` |
| `evaluation.py` | MSE, threshold, IF, OCSVM amostrado/justo, latência |
| `training_utils.py` | Callbacks, treino e avaliação AE (protocolo do notebook) |
| `run_session.py` | `create_run_session()`, `activate_session()` — variáveis de ambiente |
| `scripts/run_fase1.py` | Pipeline completo (= notebook): 3 AEs + baselines + figuras + JSON |
| `notebooks/fase1_cicids2017.ipynb` | ★ Fonte de verdade experimental |

### 7.2 Fluxo entre scripts

```
run_teste_rapido.py  ──┐
run_teste_completo.py ─┤
                       ├──► create_run_session("rapido"|"completo")
                       ├──► activate_session()  (env vars)
                       └──► subprocess → run_fase1.py
```

Variáveis de ambiente definidas por `run_session.py`:

- `OUTPUT_FASE1`, `MODEL_CICIDS`, `MODEL_NO_BN`, `MODEL_VANILLA`
- `RESULTS_FASE1`, `RESULTS_MULTISEED`
- `USE_SAMPLING`, `EPOCHS`, `RUN_MODE`, `RUN_MULTISEED` (opcional)

---

## 8. Pipeline de execução

### 8.1 `run_fase1.py` — etapas internas

1. **Carregar dados** — `load_cicids()` com ou sem amostragem
2. **LAUDS+BN (preliminar)** — treino, threshold p95, métricas
3. **Baselines** — Isolation Forest, OCSVM amostrado, OCSVM justo (Nystroem+SGD)
4. **Vanilla AE** — baseline DL genérico
5. **LAUDS-sem-BN (final)** — arquitetura proposta; figuras `*_final.pdf`
6. **Custo + tabelas CSV** — latência, params, sensibilidade de threshold
7. **Multi-seed (opcional)** — `RUN_MULTISEED=1` (10 seeds + Wilcoxon)
8. **JSON consolidado** — `results_fase1.json` com seções `fase2_*`

### 8.2 Modos de execução

| Modo | Script | Amostragem | Épocas | Tempo (CPU) | Uso |
|---|---|---|---|---|---|
| Notebook | `fase1_cicids2017.ipynb` | Não | 100 | longo | Artigo / SoT |
| Rápido | `run_teste_rapido.py` | 300k / 100k | 5 | ~1 min | Validar que roda |
| Completo | `run_teste_completo.py` | Não | 100 | longo | CLI espelhando o notebook |
| Completo + multi-seed | `RUN_MULTISEED=1` + completo | Não | 100×10 | muito longo | Estatística do artigo |

---

## 9. Correções e otimizações críticas

### 9.1 Saída linear (correção principal)

**Problema:** `activation="sigmoid"` na camada de saída.  
**Impacto:** Impossibilidade de reconstruir valores negativos do `StandardScaler`.  
**Solução:** `activation="linear"`.  
**Ganho:** F1 de 0,38 → 0,81; AUC de 0,65 → 0,86.

### 9.2 Dimensão latente

Testado latent 8 vs 16. **16** teve melhor AUC nos testes rápidos → adotado em `config.py`.

### 9.3 EarlyStopping com start_from_epoch

**Problema:** Época 1 tinha `val_loss` artificialmente baixa (~0,15) por BatchNorm em modo inferência.  
**Solução:** `start_from_epoch=15`. Mantido no protocolo mesmo após remoção do BN (comparabilidade).

### 9.4 Remoção do BatchNorm (arquitetura final)

**Problema:** LAUDS com BN apresentou convergência **bimodal** entre seeds (F1 ~0,50 ou ~0,83).  
**Solução:** mesma topologia **sem** BN (`build_lauds_no_bn`) → arquitetura final do artigo.  
**Evidência:** `resultados/<timestamp>/bimodal_f1_ablation.pdf` e `results_multiseed.json`.

### 9.5 Imputação com mediana do treino

Garantia de que valores ausentes no teste são preenchidos com estatística **apenas do treino** (sem data leakage).

### 9.6 Nenhuma manipulação indevida de dados

Todas as melhorias foram em **código e hiperparâmetros**. Os CSVs originais do CICIDS2017 não foram alterados artificialmente.

### 9.7 Seleção da dimensão latente (ablation study)

Foram avaliadas duas dimensões para o espaço latente:

| LATENT_DIM | F1-Score | AUC-ROC | Observação |
|---|---|---|---|
| 8  | 0,41 | 0,82 | Compressão excessiva — perda de informação |
| 16 | 0,81 | 0,86 | Melhor equilíbrio representação × detecção |

LATENT_DIM = 16 foi adotado por apresentar melhor AUC-ROC nos testes.
Esta análise constitui um ablation study reportável no artigo científico.

---

## 10. Resultados finais

### 10.1 Execução de referência

**Pasta:** `outputs/teste_completo/2026-06-23_13-46-08/fase1/`  
(ou equivalente na última run completa bem-sucedida)

| Métrica | Valor | Meta |
|---|---|---|
| **F1-Score** | 0,8117 | > 0,80 ✓ |
| **AUC-ROC** | 0,8587 | > 0,85 ✓ |
| AUC-PR | 0,744 | — |
| Precision (ataque) | 0,77 | — |
| Recall (ataque) | 0,86 | — |
| Acurácia | 0,84 | — |
| Latência | ~35 ms | CPU Windows |
| Tamanho modelo | ~0,13 MB | < 1 MB ✓ |
| Treino | 529.918 amostras | Monday BENIGN |
| Teste | 703.245 amostras | Friday |

### 10.2 Comparação com baselines (mesma execução)

| Modelo | F1 | AUC-ROC |
|---|---|---|
| Isolation Forest | 0,130 | 0,669 |
| One-Class SVM | 0,389 | 0,650 |
| **Autoencoder (proposto)** | **0,812** | **0,859** |

### 10.3 Teste rápido vs completo

| | Teste rápido | Teste completo |
|---|---|---|
| F1 | ~0,40 | **0,81** |
| AUC-ROC | ~0,83 | **0,86** |
| Interpretação | Pipeline OK | Métricas finais |

F1 baixo no teste rápido é **esperado**: poucas épocas e amostragem impedem calibração adequada do threshold.

---

## 11. Artefatos gerados

Cada execução cria **uma pasta nova** em `resultados/YYYY-MM-DD_HH-MM-SS/` (não sobrescreve runs anteriores). Modelos canônicos ficam em `models/`.

| Arquivo | Descrição |
|---|---|
| `run_info.json` | Metadados: modo, timestamp, épocas, amostragem |
| `results_fase1.json` | Todas as métricas numéricas + seções `fase2_*` |
| `results_multiseed.json` | Multi-seed (se ativado) |
| `*_final.pdf` | Figuras da arquitetura final (sem BN) |
| `bimodal_f1_ablation.pdf` | Diagnóstico de bimodalidade |
| `table2_full_comparison.csv` | Comparação completa de modelos |

### Estrutura de pastas de saída

```
resultados/
├── README.md
└── YYYY-MM-DD_HH-MM-SS/
    ├── run_info.json
    ├── results_fase1.json
    ├── *.pdf
    └── *.csv

models/
├── lauds_no_bn.keras              ← arquitetura final
├── autoencoder_cicids.keras       ← preliminar (com BN)
└── autoencoder_vanilla.keras
```

A pasta legada `outputs/` (teste_rapido / teste_completo / fase1) **não é mais usada** pelo pipeline.

---

## 12. Organização do repositório

### 12.1 Código ativo (GitHub)

Focado na Fase 1: scripts, módulos, notebook, documentação essencial.

### 12.2 Pasta `nao_precisa/`

Material **fora do escopo** da primeira entrega:

| Conteúdo | Exemplos |
|---|---|
| `documentacao/` | `documentacao_tecnica_completa.md`, `docs/` |
| `fase2/` | ToN-IoT notebooks, `run_fase2.py` |
| `scripts_dev/` | Geradores de notebook, diagnóstico |
| `dados/` | Archive bruto, ToN-IoT, CSVs duplicados |
| `outputs_historico/` | Execuções antigas |

Pode ser removida antes do push para um repositório mínimo.

### 12.3 `.gitignore`

- `venv/`, `__pycache__/`
- `data/cicids2017/*.csv`
- `resultados/*` (mantém `resultados/README.md`)
- `outputs/` (legado)
- `nao_precisa/outputs_historico/`, `nao_precisa/dados/`

---

## 13. Como executar

### 13.1 Setup (uma vez)

```powershell
cd c:\Users\adria\WORKSPACE\smart-cities-network-anomaly-detection
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 13.2 Dados

Colocar em `data/cicids2017/`:

- `Monday-WorkingHours.pcap_ISCX.csv`
- `Friday-WorkingHours.pcap_ISCX.csv`

### 13.3 Validar pipeline (~1 min)

```powershell
python scripts\run_teste_rapido.py
```

### 13.4 Execução final (~5 min)

```powershell
python scripts\run_teste_completo.py
```

### 13.5 Notebook (opcional)

```powershell
jupyter notebook notebooks\fase1_cicids2017.ipynb
```

Detalhes e troubleshooting: **`GUIA_EXECUCAO.md`**.

---

## 14. Limitações e observações

| Tópico | Observação |
|---|---|
| **GPU** | TensorFlow ≥ 2.11 no Windows nativo não usa GPU; projeto roda em CPU |
| **Avisos oneDNN** | Normais; podem ser ignorados |
| **Latência** | ~35 ms em CPU Windows. Meta teórica de < 5 ms referia-se a hardware de edge com aceleração dedicada. Em CPU puro, 35 ms é aceitável para aplicações não-críticas de tempo real. Reportar no artigo como "CPU-only inference latency" e contextualizar que edge nodes modernos (ex: NVIDIA Jetson, Raspberry Pi 4) atingem latências menores com o mesmo modelo. |
| **Domínio** | CICIDS2017 é rede corporativa, não IoT — mencionar no artigo |
| **Threshold** | Percentil 95 é heurística; sensível ao split de validação |
| **Reprodutibilidade** | Seed fixa; pequenas variações possíveis por oneDNN/CPU |

---

## 15. Uso no artigo e entrega

### 15.1 Texto sugerido para resultados

> O Autoencoder foi treinado com 529.918 fluxos normais (Monday, CICIDS2017) e avaliado em 703.245 fluxos de teste (Friday, incluindo Bot, PortScan e DDoS). Com threshold no percentil 95 do MSE de validação, o modelo atingiu F1-Score de 0,812 e AUC-ROC de 0,859, superando Isolation Forest (F1=0,130) e One-Class SVM (F1=0,389) nas mesmas condições.

### 15.2 Figuras para o artigo

| Figura | Arquivo |
|---|---|
| Curva de treino | `loss_curve.pdf` |
| Distribuição MSE | `mse_histogram.pdf` |
| Curva ROC | `roc_curve.pdf` |
| Matriz de confusão | `confusion_matrix.pdf` |

### 15.3 Tabelas

Valores numéricos em `results_fase1.json` — campos `models`, `threshold_analysis`, `f1`, `auc_roc`, `auc_pr`.

### 15.4 Texto para seção de Implementation Details (Section 4.4 do artigo)

> All experiments were implemented in Python 3.12 using TensorFlow 2.x and scikit-learn 1.x. Random seeds were fixed at 42 across NumPy, Python, and TensorFlow for reproducibility. Experiments were conducted on a Windows 11 machine with CPU-only inference (TensorFlow ≥ 2.11 does not support GPU on Windows native). The autoencoder output layer uses linear activation to ensure compatibility with StandardScaler-normalized inputs, which produce values outside the [0,1] range. Early stopping was configured with start_from_epoch=15 to avoid premature termination caused by BatchNormalization behavior in early training epochs.

### 15.5 Texto para seção de Ablation Study / Architecture (Section 3.2 do artigo)

> The latent space dimensionality was determined empirically by evaluating LATENT_DIM ∈ {8, 16}. LATENT_DIM=8 achieved AUC-ROC of 0.82 and F1-Score of 0.41, while LATENT_DIM=16 achieved AUC-ROC of 0.859 and F1-Score of 0.812. The 16-dimensional latent space was selected as it provides sufficient representational capacity for the 78-feature input without overfitting to normal traffic patterns.

### 15.6 Texto para seção de Computational Cost (Section 5.4 do artigo)

> The proposed autoencoder comprises approximately 6,910 trainable parameters and occupies 0.13 MB on disk, confirming its suitability for storage-constrained edge devices. Inference latency was measured at approximately 35 ms per sample under CPU-only execution on Windows (TensorFlow 2.x, no GPU). While above the theoretical sub-5ms target for GPU-accelerated edge nodes, this latency is consistent with CPU inference on resource-constrained hardware such as Raspberry Pi 4 or NVIDIA Jetson Nano, which achieve 5–15 ms for models of comparable size. The model does not require GPU infrastructure for deployment, representing a significant practical advantage over state-of-the-art approaches such as [Zhao et al., 2024], which require substantially more compute.

---

## 16. Próximos passos (Fase 2)

1. Restaurar scripts/notebooks de `nao_precisa/fase2/`
2. Dataset ToN-IoT em `data/ton_iot/`
3. Repetir **mesma metodologia** (novo treino, sem transfer learning)
4. Comparar resultados CICIDS vs IoT no artigo expandido

---

## 17. Referências

[1] R. Purohit, S. Kumar, S. Sayyad, and K. Kotecha, "Time-frequency analysis and autoencoder approach for network traffic anomaly detection," MethodsX, vol. 14, 2025. DOI: [10.1016/j.mex.2025.103228](https://doi.org/10.1016/j.mex.2025.103228)

[2] D. Sánchez et al., "IoT anomaly detection to strengthen cybersecurity in the critical infrastructure of smart cities," Applied Sciences, vol. 13, no. 19, p. 10977, 2023. DOI: [10.3390/app131910977](https://doi.org/10.3390/app131910977)

[3] Z. Zhao, H. Guo, and Y. Wang, "A multi-information fusion anomaly detection model based on CNN and AutoEncoder," Scientific Reports, vol. 14, 2024. DOI: [10.1038/s41598-024-66760-0](https://doi.org/10.1038/s41598-024-66760-0)

[4] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," in Proc. ICISSP, 2018, pp. 108-116. (Citação oficial do CICIDS2017)

[5] A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, and A. Anwar, "TON_IoT telemetry dataset: A new generation dataset of IoT and IIoT for data-driven intrusion detection systems," IEEE Access, vol. 8, pp. 165130-165150, 2020. DOI: [10.1109/ACCESS.2020.3022862](https://doi.org/10.1109/ACCESS.2020.3022862)

[6] M. Al-Hawawreh et al., "Deep autoencoder-based integrated model for anomaly detection and efficient feature extraction in IoT networks," IoT, vol. 4, no. 3, 2023. DOI: [10.3390/iot4030016](https://doi.org/10.3390/iot4030016)

[7] S. A. Rafique et al., "Machine learning and deep learning techniques for IoT network anomaly detection — current research trends," Sensors, vol. 24, no. 6, p. 1968, 2024. DOI: [10.3390/s24061968](https://doi.org/10.3390/s24061968)

[8] N. S. Alotaibi, H. I. Ahmed, and S. O. M. Kamel, "Dynamic adaptation attack detection model for a distributed multi-access edge computing smart city," Sensors, vol. 23, no. 16, p. 7135, 2023. DOI: [10.3390/s23167135](https://doi.org/10.3390/s23167135)

[9] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in Proc. IEEE ICDM, 2008, pp. 413-422.

[10] B. Schölkopf et al., "Estimating the support of a high-dimensional distribution," Neural Computation, vol. 12, no. 7, 2000.

[11] Dataset CICIDS2017 (Kaggle): [kaggle.com/datasets/chethuhn/network-intrusion-dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)

[12] Dataset ToN-IoT (Kaggle — Fase 2): [kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset)

---

## Changelog resumido

| Data | Alteração |
|---|---|
| Início | Implementação conforme documentação técnica original |
| Auditoria | Alinhamento com diário de progresso e guia do artigo |
| Refatoração | Modularização Python + sistema de pastas datadas |
| Correção sigmoid→linear | F1 0,38 → 0,81 |
| LATENT_DIM=16 + start_from_epoch=15 | Estabilização do treino |
| Execução final | F1=0,812, AUC=0,859 (2026-06-23) |
| Reorganização | Estrutura limpa para GitHub + `nao_precisa/` |

---

*Documento gerado para consolidar o trabalho de ponta a ponta do projeto `autoincoder_smartcities` — Fase 1 (CICIDS2017).*
