# Detecção de Anomalias em Redes com Autoencoder — Smart Cities

Pipeline reproduzível de **detecção de intrusões não-supervisionada** em tráfego de rede, usando um **Autoencoder** treinado exclusivamente com fluxos normais e avaliado em ataques reais do dataset **CICIDS2017**.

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
   Autoencoder (treino: Monday / BENIGN apenas)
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
| **Modelo** | Autoencoder simétrico 78→32→16→**16**→16→32→78 |
| **Saída** | Ativação **linear** (compatível com `StandardScaler`) |
| **Baselines** | Isolation Forest, One-Class SVM |
| **Framework** | Python 3.12 · TensorFlow/Keras · scikit-learn |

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
- Threshold principal: **percentil 95** do MSE na validação
- Análise adicional nos percentis 90, 95 e 99 (salva em JSON)

### Seleção de hiperparâmetros (ablation study)

| `LATENT_DIM` | F1-Score | AUC-ROC | Observação |
|---|---|---|---|
| 8 | 0,41 | 0,82 | Compressão excessiva |
| **16** | **0,81** | **0,86** | Adotado — melhor equilíbrio |

---

## Arquitetura do modelo

```
Input (78)
    │
Dense(32, ReLU) + BatchNorm
    │
Dense(16, ReLU) + BatchNorm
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
| Optimizer | Adam (`lr=0.001`) |
| Batch size | 256 |
| Épocas máximas | 100 |
| Early stopping | `patience=10`, `start_from_epoch=15` |
| Parâmetros treináveis | **6.910** |
| Tamanho em disco | ~0,13 MB |

---

## Resultados

Execução de referência com dataset completo (`run_teste_completo.py`, 100 épocas, CPU Windows):

| Métrica | Autoencoder | Isolation Forest | One-Class SVM |
|---|---|---|---|
| **F1-Score** | **0,812** | 0,130 | 0,389 |
| **AUC-ROC** | **0,859** | 0,669 | 0,650 |
| AUC-PR | 0,744 | — | — |
| Precision (ataque) | 0,771 | — | — |
| Recall (ataque) | 0,857 | — | — |
| Latência (CPU) | ~35 ms/amostra | — | — |

> O teste rápido (`run_teste_rapido.py`) valida o pipeline em ~1 min, mas **não** produz métricas finais — poucas épocas e amostragem impedem calibração adequada do threshold.

---

## Estrutura do repositório

```
.
├── README.md                      # Visão geral (este arquivo)
├── requirements.txt               # Dependências Python
├── config.py                      # Hiperparâmetros e seeds globais
├── run_session.py                 # Gerenciamento de pastas datadas de saída
├── autoencoder_utils.py           # Arquitetura Keras do autoencoder
├── cicids_preprocessing.py        # Carregamento e normalização CICIDS2017
├── evaluation.py                  # MSE, threshold e métricas
├── scripts/
│   ├── prepare_data.py            # Monta CSVs a partir do archive (opcional)
│   ├── run_fase1.py               # Pipeline completo da Fase 1
│   ├── run_teste_rapido.py        # Validação rápida (~1 min)
│   └── run_teste_completo.py      # Execução final (~5 min CPU)
├── notebooks/
│   └── fase1_cicids2017.ipynb     # Notebook interativo (Restart & Run All)
├── docs/
│   ├── DOCUMENTACAO_COMPLETA.md   # Documentação técnica ponta a ponta
│   └── GUIA_EXECUCAO.md           # Comandos e troubleshooting
└── data/
    ├── README.md                  # Instruções de download dos CSVs
    └── cicids2017/                # CSVs locais (não versionados no Git)
```

**Não versionados no Git** (ver `.gitignore`): `venv/`, `outputs/`, CSVs em `data/cicids2017/`.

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
git clone https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git
cd NOME_DO_REPOSITORIO

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Coloque os CSVs em `data/cicids2017/` (mínimo: **Monday** e **Friday**). Instruções completas em [`data/README.md`](data/README.md).

```powershell
dir data\cicids2017\Monday*.csv
dir data\cicids2017\Friday*.csv
```

---

## Como executar

Cada execução cria uma pasta com data e hora — runs anteriores **não são sobrescritos**.

### Teste rápido (~1 min) — validar que o pipeline funciona

```powershell
python scripts\run_teste_rapido.py
```

Saída: `outputs\teste_rapido\YYYY-MM-DD_HH-MM-SS\fase1\`

| Parâmetro | Valor |
|---|---|
| Amostragem | 300k treino / 100k teste |
| Épocas | 5 |

### Teste completo (~5 min) — métricas finais para entrega / artigo

```powershell
python scripts\run_teste_completo.py
```

Saída: `outputs\teste_completo\YYYY-MM-DD_HH-MM-SS\fase1\`

| Parâmetro | Valor |
|---|---|
| Dataset | Completo (~530k treino / ~703k teste) |
| Épocas | 100 |

### Notebook (opcional)

```powershell
jupyter notebook notebooks\fase1_cicids2017.ipynb
```

Use **Kernel → Restart & Run All**.

---

## Artefatos gerados

Dentro de `outputs/teste_completo/.../fase1/`:

| Arquivo | Descrição |
|---|---|
| `autoencoder_cicids.keras` | Modelo treinado (Keras) |
| `results_fase1.json` | Métricas numéricas, threshold analysis, latência |
| `loss_curve.pdf` | Curva de treino/validação |
| `mse_histogram.pdf` | Distribuição MSE: normal vs ataque |
| `roc_curve.pdf` | ROC comparativa (AE vs baselines) |
| `confusion_matrix.pdf` | Matriz de confusão |
| `run_info.json` | Metadados da execução (modo, timestamp, épocas) |

---

## Documentação complementar

| Documento | Conteúdo |
|---|---|
| [`docs/DOCUMENTACAO_COMPLETA.md`](docs/DOCUMENTACAO_COMPLETA.md) | Histórico de desenvolvimento, correções críticas, textos para o artigo |
| [`docs/GUIA_EXECUCAO.md`](docs/GUIA_EXECUCAO.md) | Comandos passo a passo e solução de problemas |
| [`data/README.md`](data/README.md) | Download e preparação dos CSVs CICIDS2017 |

**Ordem sugerida para revisores:**

1. Este `README.md`
2. `docs/DOCUMENTACAO_COMPLETA.md`
3. `scripts/run_fase1.py` + `config.py`
4. `notebooks/fase1_cicids2017.ipynb`

---

## Limitações

| Tópico | Observação |
|---|---|
| **Domínio** | CICIDS2017 é tráfego corporativo/laboratorial, não IoT |
| **GPU** | Execução em CPU no Windows nativo (TensorFlow ≥ 2.11) |
| **Latência** | ~35 ms/amostra em CPU; meta teórica de < 5 ms assume hardware edge dedicado |
| **Threshold** | Percentil 95 é heurística; sensível ao split de validação |
| **Dados** | CSVs devem ser baixados localmente — não inclusos no repositório |

---

## Próximos passos

**Fase 2 (planejada):** repetir a mesma metodologia no dataset **ToN-IoT**, em domínio IoT, com treino independente (sem transfer learning entre fases).

---

## Referências

- I. Sharafaldin et al., *Toward generating a new intrusion detection dataset*, ICISSP, 2018 — CICIDS2017
- F. T. Liu et al., *Isolation forest*, IEEE ICDM, 2008
- B. Schölkopf et al., *Estimating the support of a high-dimensional distribution*, Neural Computation, 2000
- Dataset: [CICIDS2017 — Kaggle](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)

Lista completa de referências científicas em [`docs/DOCUMENTACAO_COMPLETA.md`](docs/DOCUMENTACAO_COMPLETA.md#17-referências).

---

## Licença

Projeto acadêmico. Consulte a instituição de ensino para termos de uso. O dataset CICIDS2017 possui licença própria — ver [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/index.html).
