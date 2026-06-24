# Dados — CICIDS2017

Os CSVs **não são versionados no Git** (arquivos grandes). Baixe e coloque manualmente.

---

## Arquivos obrigatórios (Fase 1)

```
data/cicids2017/Monday-WorkingHours.pcap_ISCX.csv
data/cicids2017/Friday-WorkingHours.pcap_ISCX.csv
```

| Arquivo | Uso |
|---|---|
| **Monday** | Treino — apenas tráfego BENIGN (~530k linhas) |
| **Friday** | Teste — BENIGN + ataques (~703k linhas) |

---

## Onde baixar

- Kaggle: [Network Intrusion Dataset (CICIDS2017)](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)
- Ou site oficial do Canadian Institute for Cybersecurity

---

## Preparar a partir dos CSVs brutos

Se você tiver os arquivos separados por dia (como no Kaggle), coloque-os em:

```
nao_precisa/dados/archive/
```

Depois rode:

```powershell
python scripts\prepare_data.py
```

Isso combina Friday (3 arquivos) e Thursday (2 arquivos) e copia Monday/Tuesday/Wednesday para `data/cicids2017/`.

---

## Verificação

```powershell
dir data\cicids2017\Monday*.csv
dir data\cicids2017\Friday*.csv
```

O pipeline exige **78 features** após limpeza. Se der erro de dimensão, os CSVs estão incompletos ou corrompidos.
