"""Character-level CNN.

Padding: both convolutions use "same" padding. Conv1D and pooling do not apply a
mask, so the padding id has its own learned embedding; global max pooling takes
the strongest response of each filter wherever it occurs.
"""
import keras
from keras import layers


def build(config: dict, vocab_size: int, max_len: int) -> keras.Model:
    inputs = keras.Input((max_len,), dtype="int32", name="characters")
    x = layers.Embedding(vocab_size, config["embedding_dim"], name="char_embedding")(inputs)
    x = layers.Conv1D(config["filters"][0], config["kernel_sizes"][0], padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(config["filters"][1], config["kernel_sizes"][1], padding="same", activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(config["dense_units"], activation="relu", name="representation")(x)
    x = layers.Dropout(config["dropout"])(x)
    outputs = layers.Dense(1, activation="sigmoid", name="malicious_probability")(x)
    return keras.Model(inputs, outputs, name="cnn")
