"""Constantes globais — Fase 1 (CICIDS2017)."""
import random

import numpy as np
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Modelo
LATENT_DIM = 16  # Testado: 8 (AUC=0.82) vs 16 (AUC=0.86). 16 adotado.
EPOCHS = 100
BATCH_SIZE = 256
VAL_SPLIT = 0.2
LEARNING_RATE = 0.001
PATIENCE_ES = 10
PATIENCE_LR = 5
ES_MIN_DELTA = 0.0
PERCENTILE = 95
CONTAMINATION = 0.05
OCSVM_SAMPLE = 10_000

# Teste rápido (~10 min)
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

# Saídas (scripts usam pasta datada via run_session.py)
OUTPUT_TESTE_RAPIDO = "./outputs/teste_rapido/"
OUTPUT_TESTE_COMPLETO = "./outputs/teste_completo/"
OUTPUT_FASE1 = "./outputs/fase1/"
MODEL_CICIDS = "./models/autoencoder_cicids.keras"
RESULTS_FASE1 = "./outputs/fase1/results_fase1.json"
