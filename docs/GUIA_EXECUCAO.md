# Guia de Execução — Fase 1 (CICIDS2017)

Comandos para configurar, validar e rodar a **execução final** do projeto.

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
cd c:\Users\adria\WORKSPACE\autoincoder_smartcities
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

Confirme:

```powershell
dir data\cicids2017\Monday*.csv
dir data\cicids2017\Friday*.csv
```

---

## 4. Como rodar

Cada execução cria uma **pasta com data e hora** — runs anteriores não são sobrescritos.

### Teste rápido (~1 min) — validar que funciona

```powershell
python scripts\run_teste_rapido.py
```

Saída: `outputs\teste_rapido\YYYY-MM-DD_HH-MM-SS\fase1\`

| Parâmetro | Valor |
|---|---|
| Amostragem | 300k treino / 100k teste |
| Épocas | 5 |
| Métricas | Baixas (normal) — só valida o pipeline |

### Teste completo (~5 min) — entrega / artigo

```powershell
python scripts\run_teste_completo.py
```

Saída: `outputs\teste_completo\YYYY-MM-DD_HH-MM-SS\fase1\`

| Parâmetro | Valor |
|---|---|
| Dataset | Completo (529k / 703k) |
| Épocas | 100 |
| Métricas esperadas | F1 ≈ 0,81 \| AUC-ROC ≈ 0,86 |

---

## 5. Arquivos gerados

Dentro de `outputs/teste_completo/.../fase1/`:

| Arquivo | Uso |
|---|---|
| `run_info.json` | Metadados da execução |
| `autoencoder_cicids.keras` | Modelo treinado |
| `loss_curve.pdf` | Curva de treino |
| `mse_histogram.pdf` | MSE normal vs ataque |
| `roc_curve.pdf` | ROC vs baselines |
| `confusion_matrix.pdf` | Matriz de confusão |
| `results_fase1.json` | Todas as métricas numéricas |

---

## 6. Notebook (opcional)

```powershell
jupyter notebook notebooks\fase1_cicids2017.ipynb
```

Kernel → Restart & Run All.

---

## 7. Configurações (`config.py`)

| Parâmetro | Padrão | Descrição |
|---|---|---|
| `LATENT_DIM` | 16 | Dimensão do espaço latente |
| `EPOCHS` | 100 | Épocas máximas |
| `PERCENTILE` | 95 | Percentil do threshold |
| `BATCH_SIZE` | 256 | Tamanho do batch |
| `RAPID_EPOCHS` | 5 | Épocas do teste rápido |

---

## 8. Solução de problemas

**`ModuleNotFoundError: tensorflow`**  
→ Ative o venv e rode `pip install -r requirements.txt`.

**`Esperado 78 features, obtido X`**  
→ CSVs incompletos. Rode `python scripts\prepare_data.py` (requer CSVs em `nao_precisa/dados/archive/`).

**Avisos oneDNN / GPU no Windows**  
→ Normais. O projeto roda em CPU.

**Teste rápido com F1 baixo**  
→ Esperado. Use o teste completo para métricas finais.

---

## 9. Referência rápida

```powershell
# Setup
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Teste rápido
python scripts\run_teste_rapido.py

# Execução final
python scripts\run_teste_completo.py
```
