# Guia de Execução — Fase 1 (CICIDS2017)

Comandos para configurar, validar e rodar o projeto.

**Fonte de verdade:** `notebooks/fase1_cicids2017.ipynb`  
**Arquitetura final:** LAUDS **sem** BatchNorm (`models/lauds_no_bn.keras`)  
**Resultados:** cada execução cria `resultados/YYYY-MM-DD_HH-MM-SS/`

---

## 1. Pré-requisitos

| Item | Requisito |
|---|---|
| Python | 3.10, 3.11 ou **3.12** |
| RAM | 8 GB mínimo (16 GB recomendado) |
| SO | Windows 10/11 (testado) |
| GPU | Não necessária (TensorFlow em CPU) |

---

## 2. Setup (uma vez)

```powershell
cd c:\Users\adria\WORKSPACE\smart-cities-network-anomaly-detection
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se der erro de política de execução:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

## 3. Dados

Arquivos obrigatórios em `data/cicids2017/`:

```
Monday-WorkingHours.pcap_ISCX.csv    ← treino (só BENIGN)
Friday-WorkingHours.pcap_ISCX.csv    ← teste (BENIGN + ataques)
```

Ver `data/README.md` para download e preparação.

```powershell
dir data\cicids2017\Monday*.csv
dir data\cicids2017\Friday*.csv
```

---

## 4. Como rodar

### Notebook (recomendado — artigo / resultados oficiais)

```powershell
jupyter notebook notebooks\fase1_cicids2017.ipynb
```

Kernel → **Restart & Run All**.

Saída: `resultados\YYYY-MM-DD_HH-MM-SS\` + `models\`.

### Teste rápido CLI (~1 min)

```powershell
python scripts\run_teste_rapido.py
```

| Parâmetro | Valor |
|---|---|
| Amostragem | 300k treino / 100k teste |
| Épocas | 5 |
| Métricas | Baixas (normal) — só valida o pipeline |

### Teste completo CLI

```powershell
python scripts\run_teste_completo.py
```

| Parâmetro | Valor |
|---|---|
| Dataset | Completo (529k / 703k) |
| Épocas | 100 |
| Modelos | LAUDS+BN, LAUDS-sem-BN, vanilla + baselines |

Multi-seed (opcional, caro):

```powershell
$env:RUN_MULTISEED="1"; python scripts\run_teste_completo.py
```

---

## 5. Arquivos gerados

Cada execução cria **uma pasta nova** (não sobrescreve a anterior):

```
resultados/
└── YYYY-MM-DD_HH-MM-SS/
    ├── run_info.json
    ├── results_fase1.json
    ├── results_multiseed.json
    ├── table2_full_comparison.csv
    ├── *_final.pdf
    └── ...
```

| Arquivo | Uso |
|---|---|
| `lauds_no_bn.keras` (em `models/`) | Modelo **final** (sem BN) |
| `autoencoder_cicids.keras` | Preliminar (com BN) |
| `autoencoder_vanilla.keras` | Baseline DL |
| `results_fase1.json` | Métricas + seções `fase2_*` |
| `results_multiseed.json` | 10 seeds (notebook / `RUN_MULTISEED=1`) |
| `*_final.pdf` | Figuras da arquitetura final |
| `bimodal_f1_ablation.pdf` | Diagnóstico de bimodalidade |

---

## 6. Configurações (`config.py`)

| Parâmetro | Padrão | Descrição |
|---|---|---|
| `LATENT_DIM` | 16 | Dimensão latente do LAUDS |
| `VANILLA_LATENT_DIM` | 32 | Latente do AE vanilla |
| `EPOCHS` | 100 | Épocas máximas |
| `PERCENTILE` | 95 | Percentil do threshold |
| `BATCH_SIZE` | 256 | Tamanho do batch |
| `SEEDS` | 10 valores | Multi-seed do artigo |
| `RESULTADOS_ROOT` | `./resultados/` | Raiz das pastas datadas |
| `MODEL_NO_BN` | `./models/lauds_no_bn.keras` | Arquitetura final |
| `RAPID_EPOCHS` | 5 | Épocas do teste rápido |

---

## 7. Solução de problemas

**`ModuleNotFoundError: tensorflow`**  
→ Ative o venv e rode `pip install -r requirements.txt`.

**`Esperado 78 features, obtido X`**  
→ CSVs incompletos. Rode `python scripts\prepare_data.py`.

**Avisos oneDNN / GPU no Windows**  
→ Normais. O projeto roda em CPU.

**Teste rápido com F1 baixo**  
→ Esperado. Use o notebook ou o teste completo para métricas finais.

**F1 do LAUDS+BN varia muito entre seeds**  
→ Esperado (bimodalidade). Use LAUDS **sem** BN como modelo final.

---

## 8. Referência rápida

```powershell
# Setup
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Artigo / resultados oficiais
jupyter notebook notebooks\fase1_cicids2017.ipynb

# CLI
python scripts\run_teste_rapido.py
python scripts\run_teste_completo.py
```
