"""Custom Keras layers shared by the sequence models."""
import keras
from keras import ops


@keras.saving.register_keras_serializable(package="safeurl")
class PooledPaddingMask(keras.layers.Layer):
    """Boolean mask of the time steps that still contain real characters after max pooling."""

    def __init__(self, pool_size: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.pool_size = pool_size

    def call(self, token_ids):
        # Padding is at the end, so a pooled step is real when its first position is real.
        return ops.not_equal(token_ids[:, :: self.pool_size], 0)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], (input_shape[1] + self.pool_size - 1) // self.pool_size)

    def get_config(self):
        return {**super().get_config(), "pool_size": self.pool_size}
