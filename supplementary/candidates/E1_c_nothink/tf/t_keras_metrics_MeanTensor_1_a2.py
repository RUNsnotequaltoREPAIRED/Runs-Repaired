"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.MeanTensor
tf.keras.metrics.MeanTensor(name='mean_tensor',dtype=None,shape=None)
"""
import tensorflow as tf
import numpy as np

input_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
mean_tensor = tf.keras.metrics.MeanMetricTensor()
mean_tensor.update_state(input_data)