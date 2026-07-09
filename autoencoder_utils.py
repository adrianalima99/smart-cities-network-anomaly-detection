"""Arquiteturas Keras — Fase 1 (CICIDS2017).

Fonte de verdade: notebooks/fase1_cicids2017.ipynb

- build_autoencoder: LAUDS preliminar COM BatchNorm (instável entre seeds)
- build_lauds_no_bn: LAUDS FINAL SEM BatchNorm (arquitetura proposta)
- build_vanilla_autoencoder: baseline DL genérico (78→64→32→64→78)
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import LEARNING_RATE, SEED


def build_autoencoder(input_dim, latent_dim=16, name="autoencoder"):
    """LAUDS preliminar com BatchNorm (Fase 1 original).

    Mantido para ablação / comparação. A arquitetura final do artigo é
    ``build_lauds_no_bn`` (sem BN).
    """
    inputs = keras.Input(shape=(input_dim,), name="input")

    x = layers.Dense(32, activation="relu", name="enc_dense_1")(inputs)
    x = layers.BatchNormalization(name="enc_bn_1")(x)
    x = layers.Dense(16, activation="relu", name="enc_dense_2")(x)
    x = layers.BatchNormalization(name="enc_bn_2")(x)
    encoded = layers.Dense(latent_dim, activation="relu", name="latent")(x)

    x = layers.Dense(16, activation="relu", name="dec_dense_1")(encoded)
    x = layers.Dense(32, activation="relu", name="dec_dense_2")(x)
    # Saída linear: compatível com StandardScaler (valores podem ser negativos)
    decoded = layers.Dense(input_dim, activation="linear", name="output")(x)

    model = keras.Model(inputs, decoded, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_lauds_no_bn(input_dim, latent_dim=16, seed=SEED, name="lauds_no_bn"):
    """LAUDS sem BatchNorm — arquitetura final proposta.

    Mesma largura/profundidade do LAUDS original, sem BN.
    Params: 6.718 (vs 6.910 com BN — diferença = custo das camadas BN).
    """
    tf.keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(input_dim,), name="input")
    x = layers.Dense(32, activation="relu", name="enc_dense_1")(inp)
    x = layers.Dense(latent_dim, activation="relu", name="enc_dense_2")(x)
    x = layers.Dense(latent_dim, activation="relu", name="latent")(x)
    x = layers.Dense(latent_dim, activation="relu", name="dec_dense_1")(x)
    x = layers.Dense(32, activation="relu", name="dec_dense_2")(x)
    out = layers.Dense(input_dim, activation="linear", name="output")(x)
    model = keras.Model(inp, out, name=name)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def build_vanilla_autoencoder(input_dim, latent_dim=32, seed=SEED):
    """Autoencoder genérico (sem BN, sem calibração de latent_dim do LAUDS).

    Baseline de deep learning genérico para isolar o ganho do design do LAUDS.
    """
    tf.random.set_seed(seed)
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(latent_dim, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)
    model = keras.Model(inp, out, name="autoencoder_vanilla")
    model.compile(optimizer="adam", loss="mse")
    return model
