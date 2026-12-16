# Task 1: import TensorFlow 2.19.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(3, 3))

# Task 3: Call the API tf.keras.metrics.MeanRelativeError
# tf.keras.metrics.MeanRelativeError(normalizer, name=None, dtype=None)
# NOTE: MeanRelativeError was removed in Keras 3 (TF >= 2.16).
# It is reproduced here using tf.keras.metrics.Mean.
class MeanRelativeError(tf.keras.metrics.Mean):
    def __init__(self, normalizer, name="mean_relative_error", dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.normalizer = normalizer

    def update_state(self, y_true, y_pred, sample_weight=None):
        relative_errors = tf.math.divide_no_nan(
            tf.abs(y_true - y_pred),
            tf.cast(self.normalizer, y_true.dtype),
        )
        return super().update_state(relative_errors, sample_weight=sample_weight)


mean_relative_error = MeanRelativeError(normalizer=1.0)
mean_relative_error.update_state(y_true=input_data, y_pred=input_data)
mean_relative_error.reset_state()

print("MeanRelativeError result:", mean_relative_error.result().numpy())