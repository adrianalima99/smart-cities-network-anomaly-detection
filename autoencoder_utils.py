"""Funções compartilhadas entre Fase 1 e Fase 2."""
from tensorflow import keras
from tensorflow.keras import layers

from config import LEARNING_RATE


def build_autoencoder(input_dim, latent_dim=8, name="autoencoder"):
    """Autoencoder simétrico para detecção de anomalias em tráfego de rede."""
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
