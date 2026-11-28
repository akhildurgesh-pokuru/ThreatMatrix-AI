"""Project extension (not from the paper): CNN-BiLSTM character branch fused with a numeric branch."""
import keras
from keras import layers

from models.cnn_bilstm.architecture import character_branch


def build(config: dict, vocab_size: int, max_len: int, n_features: int) -> keras.Model:
    characters = keras.Input((max_len,), dtype="int32", name="characters")
    features = keras.Input((n_features,), name="features")
    chars = character_branch(config, characters, vocab_size)
    first, second = config["numeric_units"]
    numeric = layers.Dense(first, activation="relu")(features)
    numeric = layers.BatchNormalization()(numeric)
    numeric = layers.Dense(second, activation="relu", name="numeric_representation")(numeric)
    x = layers.Concatenate(name="fusion")([chars, numeric])
    x = layers.Dense(config["fusion_units"][0], activation="relu")(x)
    x = layers.Dropout(config["dropout"])(x)
    x = layers.Dense(config["fusion_units"][1], activation="relu", name="representation")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="malicious_probability")(x)
    return keras.Model([characters, features], outputs, name="dual_input_hybrid")
