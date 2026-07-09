"""Constantes globais — Fase 1 (CICIDS2017).

Fonte de verdade experimental: notebooks/fase1_cicids2017.ipynb
Arquitetura final proposta: LAUDS sem BatchNorm (78→32→16→16→16→32→78).
"""
import random

import numpy as np
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Multi-seed (artigo) — 10 seeds para Wilcoxon com poder estatístico adequado
SEEDS = [42, 123, 7, 2024, 99, 11, 555, 777, 2025, 31]

# Modelo
LATENT_DIM = 16  # Testado: 8 (AUC≈0.82) vs 16 (AUC≈0.86). 16 adotado.
VANILLA_LATENT_DIM = 32  # Baseline DL genérico (78→64→32→64→78)
EPOCHS = 100
BATCH_SIZE = 256
VAL_SPLIT = 0.2
LEARNING_RATE = 0.001  # Usado no LAUDS com BN (build_autoencoder)
PATIENCE_ES = 10
PATIENCE_LR = 5
ES_MIN_DELTA = 0.0
ES_START_FROM_EPOCH = 15
PERCENTILE = 95
CONTAMINATION = 0.05
OCSVM_SAMPLE = 10_000
NYSTROEM_COMPONENTS = 500
BIMODAL_GAP_THRESHOLD = 0.10

# Teste rápido (~1–10 min)
USE_SAMPLING = False
TRAIN_SAMPLE_N = 300_000
TEST_SAMPLE_N = 100_000
RAPID_EPOCHS = 5

# Dados e execução
EXPECTED_INPUT_DIM = 78
PREDICT_BATCH = 512
LATENCY_RUNS = 1000
DATA_CICIDS = "./data/cicids2017/"
CICIDS_DIR = DATA_CICIDS

# Saídas (scripts usam pasta datada via run_session.py; notebook usa OUTPUT_FASE1 fixo)
OUTPUT_TESTE_RAPIDO = "./outputs/teste_rapido/"
OUTPUT_TESTE_COMPLETO = "./outputs/teste_completo/"
OUTPUT_FASE1 = "./outputs/fase1/"

# Modelos
MODEL_CICIDS = "./models/autoencoder_cicids.keras"  # LAUDS preliminar (com BN)
MODEL_NO_BN = "./models/lauds_no_bn.keras"  # Arquitetura final proposta
MODEL_VANILLA = "./models/autoencoder_vanilla.keras"

# Resultados
RESULTS_FASE1 = "./outputs/fase1/results_fase1.json"
RESULTS_MULTISEED = "./outputs/fase1/results_multiseed.json"
