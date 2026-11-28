"""Dense network on standardised lexical features."""
import keras
from keras import layers


def build(config: dict, n_features: int) -> keras.Model:
    first, second, third = config["units"]
    inputs = keras.Input((n_features,), name="features")
    x = layers.Dense(first, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config["dropout"])(x)
    x = layers.Dense(second, activation="relu")(x)
    x = layers.Dense(third, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="malicious_probability")(x)
    return keras.Model(inputs, outputs, name="mlp")
