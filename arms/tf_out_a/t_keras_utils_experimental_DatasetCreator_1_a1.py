"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Create the input dataset (DatasetCreator replacement for TF 2.19 / Keras 3)
"""

import numpy as np
import tensorflow as tf

print("TensorFlow version:", tf.__version__)


def gen_data():
    """
    Generate input data
    """
    x = np.arange(0, 10, 0.1)
    y = np.sin(x)
    return (x, y)


(x, y) = gen_data()

try:
    # Original API path (removed in Keras 3 / TF >= 2.16)
    dataset = tf.keras.utils.experimental.DatasetCreator(gen_data)
except AttributeError:
    # Fallback: emulate DatasetCreator behaviour with tf.data
    class DatasetCreator:
        def __init__(self, dataset_fn, input_options=None):
            self.dataset_fn = dataset_fn
            self.input_options = input_options

        def __call__(self, *args, **kwargs):
            return self.dataset_fn(*args, **kwargs)

        def create_dataset(self):
            return tf.data.Dataset.from_tensor_slices(self.dataset_fn())

    dataset = DatasetCreator(gen_data).create_dataset()

for batch in dataset.batch(4).take(1):
    print(batch)