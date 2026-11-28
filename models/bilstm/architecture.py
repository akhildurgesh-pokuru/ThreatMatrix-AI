"""Character-level bidirectional LSTM (no convolutions). Padding steps are masked."""
import keras
from keras import layers


def build(config: dict, vocab_size: int, max_len: int) -> keras.Model:
    inputs = keras.Input((max_len,), dtype="int32", name="characters")
    x = layers.Embedding(vocab_size, config["embedding_dim"], mask_zero=True, name="char_embedding")(inputs)
    x = layers.Bidirectional(layers.LSTM(config["lstm_units"]))(x)
    x = layers.Dense(config["dense_units"], activation="relu", name="representation")(x)
    x = layers.Dropout(config["dropout"])(x)
    outputs = layers.Dense(1, activation="sigmoid", name="malicious_probability")(x)
    return keras.Model(inputs, outputs, name="bilstm")
