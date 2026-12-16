"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.MeanTensor
tf.metrics.MeanTensor(name='mean_tensor',dtype=None,shape=None)
"""
import numpy as np
import tensorflow as tf

input_data = np.random.randint(0, 100, (10, 10))
input_tensor = tf.convert_to_tensor(input_data, dtype=tf.float32)
mean_tensor = tf.keras.metrics.MeanTensor('mean_tensor')