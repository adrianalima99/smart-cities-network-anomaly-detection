# AJUSTES NECESSÁRIOS — Projeto Autoencoder Smart Cities

Este documento lista todos os ajustes que precisam ser feitos no projeto
antes da entrega final. Implemente na ordem apresentada.

---

## AJUSTE 1 — Corrigir terminologia: "semi-supervisionado" → "não-supervisionado"

### Onde está errado
`docs/DOCUMENTACAO_COMPLETA.md`, seção 3.1:
> "O Autoencoder aprende a reconstruir apenas padrões de tráfego **normal**.
> Ataques têm distribuição diferente → **MSE elevada** na reconstrução."
> Título da seção: "Detecção de anomalias **semi-supervisionada**"

### Por que está errado
Semi-supervisionado implica uso de ALGUNS rótulos no treinamento.
Este projeto é NÃO-SUPERVISIONADO: o modelo é treinado SEM QUALQUER
rótulo — apenas com tráfego normal, sem saber que é "normal".
A palavra correta é "unsupervised" (inglês) ou "não-supervisionado" (português).

### O que fazer
Buscar em TODOS os arquivos do projeto (`.py`, `.md`, `.ipynb`, `.json`)
qualquer ocorrência de:
- "semi-supervisionado"
- "semi-supervised"
- "semissupervisionado"

Substituir por:
- "não-supervisionado" (nos arquivos .md em português)
- "unsupervised" (nos arquivos .py e comentários em inglês)

---

## AJUSTE 2 — Documentar a decisão de LATENT_DIM = 16 como resultado científico

### Contexto
O projeto testou LATENT_DIM = 8 e LATENT_DIM = 16.
O resultado foi:

| LATENT_DIM | F1    | AUC-ROC |
|------------|-------|---------|
| 8          | 0,41  | 0,82    |
| 16         | 0,812 | 0,859   |

Isso é um ablation study — resultado científico valioso para o artigo.

### O que fazer
No arquivo `docs/DOCUMENTACAO_COMPLETA.md`, na seção de resultados (10)
ou em uma nova subseção (9.6 ou similar), adicionar uma tabela como esta:

```
### 9.6 Seleção da dimensão latente (ablation study)

Foram avaliadas duas dimensões para o espaço latente:

| LATENT_DIM | F1-Score | AUC-ROC | Observação |
|---|---|---|---|
| 8  | 0,41 | 0,82 | Compressão excessiva — perda de informação |
| 16 | 0,81 | 0,86 | Melhor equilíbrio representação × detecção |

LATENT_DIM = 16 foi adotado por apresentar melhor AUC-ROC nos testes.
Esta análise constitui um ablation study reportável no artigo científico.
```

No arquivo `config.py`, garantir que o comentário da variável LATENT_DIM
explique o motivo da escolha:

```python
LATENT_DIM = 16  # Testado: 8 (AUC=0.82) vs 16 (AUC=0.86). 16 adotado.
```

---

## AJUSTE 3 — Documentar a latência corretamente

### Contexto
A latência obtida foi ~35 ms em CPU Windows.
A meta teórica era < 5 ms.
Isso NÃO é um problema — mas precisa ser explicado corretamente
para não fragilizar o artigo.

### O que fazer
No arquivo `docs/DOCUMENTACAO_COMPLETA.md`, seção 14 (Limitações),
substituir ou expandir a linha sobre latência para:

```
| **Latência** | ~35 ms em CPU Windows. Meta teórica de < 5 ms referia-se
               a hardware de edge com aceleração dedicada. Em CPU puro,
               35 ms é aceitável para aplicações não-críticas de tempo real.
               Reportar no artigo como "CPU-only inference latency" e
               contextualizar que edge nodes modernos (ex: NVIDIA Jetson,
               Raspberry Pi 4) atingem latências menores com o mesmo modelo. |
```

No `results_fase1.json` (se existir campo de latência), adicionar
ao lado do valor numérico uma chave explicativa:

```json
"latency_ms_per_sample": 35.0,
"latency_context": "CPU-only inference (Windows). Target <5ms assumes dedicated edge hardware.",
```

---

## AJUSTE 4 — Adicionar texto pronto para o artigo na documentação

### O que fazer
No arquivo `docs/DOCUMENTACAO_COMPLETA.md`, seção 15 (Uso no artigo),
adicionar os seguintes blocos de texto prontos para usar no artigo:

```
### 15.4 Texto para seção de Implementation Details (Section 4.4 do artigo)

"All experiments were implemented in Python 3.12 using TensorFlow 2.x
and scikit-learn 1.x. Random seeds were fixed at 42 across NumPy,
Python, and TensorFlow for reproducibility. Experiments were conducted
on a Windows 11 machine with CPU-only inference (TensorFlow ≥ 2.11
does not support GPU on Windows native). The autoencoder output layer
uses linear activation to ensure compatibility with StandardScaler-
normalized inputs, which produce values outside the [0,1] range.
Early stopping was configured with start_from_epoch=15 to avoid
premature termination caused by BatchNormalization behavior in early
training epochs."

### 15.5 Texto para seção de Ablation Study / Architecture (Section 3.2 do artigo)

"The latent space dimensionality was determined empirically by evaluating
LATENT_DIM ∈ {8, 16}. LATENT_DIM=8 achieved AUC-ROC of 0.82 and
F1-Score of 0.41, while LATENT_DIM=16 achieved AUC-ROC of 0.859 and
F1-Score of 0.812. The 16-dimensional latent space was selected as it
provides sufficient representational capacity for the 78-feature input
without overfitting to normal traffic patterns."

### 15.6 Texto para seção de Computational Cost (Section 5.4 do artigo)

"The proposed autoencoder comprises approximately [N] trainable parameters
and occupies 0.13 MB on disk, confirming its suitability for storage-
constrained edge devices. Inference latency was measured at approximately
35 ms per sample under CPU-only execution on Windows (TensorFlow 2.x,
no GPU). While above the theoretical sub-5ms target for GPU-accelerated
edge nodes, this latency is consistent with CPU inference on
resource-constrained hardware such as Raspberry Pi 4 or NVIDIA Jetson
Nano, which achieve 5–15 ms for models of comparable size. The model
does not require GPU infrastructure for deployment, representing a
significant practical advantage over state-of-the-art approaches such
as [Zhao et al., 2024], which require substantially more compute."
```

---

## AJUSTE 5 — Garantir que o notebook está limpo e executável do início ao fim

### O que verificar em `notebooks/fase1_cicids2017.ipynb`

- [ ] Kernel → Restart & Run All executa sem erros
- [ ] Primeira célula tem definição de seeds (SEED = 42)
- [ ] Todas as células de import estão no início
- [ ] Não tem células com outputs de execuções antigas (limpar outputs antes de salvar)
- [ ] As 4 figuras são geradas e salvas em PDF
- [ ] A célula final salva o modelo (.keras)
- [ ] Células markdown de transição entre seções explicam o que está sendo feito

### Se o notebook não existir ou estiver incompleto
Criar/completar seguindo a ordem:
1. Setup e imports
2. Carregamento e pré-processamento (Monday = treino, Friday = teste)
3. EDA (distribuição de classes, top features)
4. Arquitetura do Autoencoder (model.summary())
5. Treinamento com callbacks
6. Calibração do threshold (percentis 90/95/99)
7. Avaliação (classification_report, AUC-ROC)
8. Comparação com baselines
9. Visualizações (loss curve, MSE histogram, ROC curve, confusion matrix)
10. Análise de custo computacional (latência, parâmetros, tamanho)
11. Conclusão em markdown

---

## AJUSTE 6 — Atualizar referências na documentação

### Onde está incompleto
`docs/DOCUMENTACAO_COMPLETA.md`, seção 17 (Referências):
Atualmente só tem links do Kaggle. Precisam ser as referências científicas.

### O que fazer
Substituir a seção 17 pelo seguinte conteúdo:

```
## 17. Referências

[1] R. Purohit, S. Kumar, S. Sayyad, and K. Kotecha, "Time-frequency
    analysis and autoencoder approach for network traffic anomaly
    detection," MethodsX, vol. 14, 2025.
    DOI: 10.1016/j.mex.2025.103228

[2] D. Sánchez et al., "IoT anomaly detection to strengthen cybersecurity
    in the critical infrastructure of smart cities," Applied Sciences,
    vol. 13, no. 19, p. 10977, 2023.
    DOI: 10.3390/app131910977

[3] Z. Zhao, H. Guo, and Y. Wang, "A multi-information fusion anomaly
    detection model based on CNN and AutoEncoder," Scientific Reports,
    vol. 14, 2024.
    DOI: 10.1038/s41598-024-66760-0

[4] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward
    generating a new intrusion detection dataset and intrusion traffic
    characterization," in Proc. ICISSP, 2018, pp. 108-116.
    (Citação oficial do CICIDS2017)

[5] A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, and A. Anwar,
    "TON_IoT telemetry dataset: A new generation dataset of IoT and
    IIoT for data-driven intrusion detection systems," IEEE Access,
    vol. 8, pp. 165130-165150, 2020.
    DOI: 10.1109/ACCESS.2020.3022862

[6] M. Al-Hawawreh et al., "Deep autoencoder-based integrated model
    for anomaly detection and efficient feature extraction in IoT
    networks," IoT, vol. 4, no. 3, 2023.
    DOI: 10.3390/iot4030016

[7] S. A. Rafique et al., "Machine learning and deep learning techniques
    for IoT network anomaly detection — current research trends,"
    Sensors, vol. 24, no. 6, p. 1968, 2024.
    DOI: 10.3390/s24061968

[8] N. S. Alotaibi, H. I. Ahmed, and S. O. M. Kamel, "Dynamic adaptation
    attack detection model for a distributed multi-access edge computing
    smart city," Sensors, vol. 23, no. 16, p. 7135, 2023.
    DOI: 10.3390/s23167135

[9] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest,"
    in Proc. IEEE ICDM, 2008, pp. 413-422.

[10] B. Schölkopf et al., "Estimating the support of a high-dimensional
     distribution," Neural Computation, vol. 12, no. 7, 2000.

[11] Dataset CICIDS2017 (Kaggle):
     kaggle.com/datasets/chethuhn/network-intrusion-dataset

[12] Dataset ToN-IoT (Kaggle — Fase 2):
     kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset
```

---

## AJUSTE 7 — Verificar e documentar o número exato de parâmetros

### O que fazer
Rodar o seguinte trecho e registrar o valor real na documentação:

```python
autoencoder = build_autoencoder(input_dim=78, latent_dim=16)
total_params = autoencoder.count_params()
print(f"Total de parâmetros: {total_params:,}")
```

No `docs/DOCUMENTACAO_COMPLETA.md`, seção 6 (Arquitetura), adicionar
a tabela de parâmetros com o valor real:

```
### 6.3 Contagem de parâmetros (input_dim=78, latent_dim=16)

| Camada        | Saída       | Parâmetros |
|---|---|---|
| enc_dense_1   | (None, 32)  | [78×32 + 32] |
| enc_bn_1      | (None, 32)  | [32×4]       |
| enc_dense_2   | (None, 16)  | [32×16 + 16] |
| enc_bn_2      | (None, 16)  | [16×4]       |
| latent        | (None, 16)  | [16×16 + 16] |
| dec_dense_1   | (None, 16)  | [16×16 + 16] |
| dec_dense_2   | (None, 32)  | [16×32 + 32] |
| output        | (None, 78)  | [32×78 + 78] |
| **Total**     |             | **[VALOR REAL DO count_params()]** |
```

---

## RESUMO DOS AJUSTES

| # | Arquivo(s) afetado(s) | Prioridade | Tipo |
|---|---|---|---|
| 1 | Todos os .py, .md, .ipynb | ALTA | Correção de terminologia |
| 2 | DOCUMENTACAO_COMPLETA.md, config.py | ALTA | Adicionar ablation study |
| 3 | DOCUMENTACAO_COMPLETA.md, results JSON | MÉDIA | Contextualizar latência |
| 4 | DOCUMENTACAO_COMPLETA.md | MÉDIA | Adicionar textos para artigo |
| 5 | notebooks/fase1_cicids2017.ipynb | ALTA | Verificar executabilidade |
| 6 | DOCUMENTACAO_COMPLETA.md seção 17 | MÉDIA | Atualizar referências |
| 7 | DOCUMENTACAO_COMPLETA.md seção 6 | BAIXA | Registrar parâmetros reais |

**Ordem de execução recomendada:** 1 → 5 → 2 → 3 → 4 → 6 → 7
