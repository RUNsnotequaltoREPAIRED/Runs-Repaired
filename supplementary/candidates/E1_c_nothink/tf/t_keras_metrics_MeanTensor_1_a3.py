import numpy as np
import tensorflow as tf
from tensorflow.keras.metrics import MeanMetricWrapper


class MeanTensor(MeanMetricWrapper):
    def __init__(self, name='mean_tensor', dtype=None, shape=None):
        def mean_tensor(y_true, y_pred):
            return tf.cast(y_pred, tf.float64)
        super().__init__(mean_tensor, name=name, dtype=dtype)


# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
input_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
mean_tensor = MeanTensor()
mean_tensor.update_state(input_data)