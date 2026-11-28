"""Primary research model: Conv1D extracts local character patterns, a BiLSTM reads them in order.

Both parts are trained jointly. The convolution keeps the length ("same"
padding), max pooling halves it, and a pooled padding mask stops the LSTM from
reading padding.
"""
import keras
from keras import layers

from preprocessing.keras_layers import PooledPaddingMask


def character_branch(config: dict, inputs, vocab_size: int):
    x = layers.Embedding(vocab_size, config["embedding_dim"], name="char_embedding")(inputs)
    x = layers.Conv1D(config["filters"], config["kernel_size"], padding="same", activation="relu", name="conv")(x)
    x = layers.MaxPooling1D(2, padding="same", name="pool")(x)
    mask = PooledPaddingMask(2, name="padding_mask")(inputs)
    return layers.Bidirectional(layers.LSTM(config["lstm_units"]), name="bilstm")(x, mask=mask)


def build(config: dict, vocab_size: int, max_len: int) -> keras.Model:
    inputs = keras.Input((max_len,), dtype="int32", name="characters")
    x = character_branch(config, inputs, vocab_size)
    x = layers.Dense(config["dense_units"], activation="relu", name="representation")(x)
    x = layers.Dropout(config["dropout"])(x)
    outputs = layers.Dense(1, activation="sigmoid", name="malicious_probability")(x)
    return keras.Model(inputs, outputs, name="cnn_bilstm")
