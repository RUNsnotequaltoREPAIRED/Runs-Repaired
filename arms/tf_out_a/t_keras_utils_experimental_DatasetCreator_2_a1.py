"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.experimental.DatasetCreator
tf.keras.utils.experimental.DatasetCreator(dataset_fn, input_options=None)
"""

import tensorflow as tf
import numpy as np


def input_fn():
    'Generate an input function for the Estimator.'
    ds = tf.data.Dataset.from_tensor_slices(({'a': np.array([1.0, 2.0, 3.0, 4.0])}, np.array([1, 1, 0, 0])))
    ds = ds.batch(2)
    return ds


ds = input_fn()

try:
    dataset_creator = tf.keras.utils.experimental.DatasetCreator(input_fn)
except AttributeError:
    # tf.keras.utils.experimental.DatasetCreator was removed in newer
    # Keras versions (Keras 3 / TF >= 2.16); use the dataset function directly.
    dataset_creator = input_fn