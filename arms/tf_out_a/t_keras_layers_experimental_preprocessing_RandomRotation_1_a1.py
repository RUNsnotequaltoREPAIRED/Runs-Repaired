import tensorflow as tf
import numpy as np

"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomRotation
tf.keras.layers.RandomRotation(factor, fill_mode='reflect', interpolation='bilinear', seed=None, fill_value=0.0, **kwargs)
"""
input_data = np.random.random((10, 3, 3, 1))
layer = tf.keras.layers.RandomRotation(factor=0.5)
output_data = layer(input_data)
print(output_data)