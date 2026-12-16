"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomRotation
tf.keras.layers.RandomRotation(factor, fill_mode='reflect', interpolation='bilinear', seed=None, fill_value=0.0, **kwargs)
"""
import numpy as np
import tensorflow as tf

input_data = np.random.random((1, 5, 5, 3))
rotation_layer = tf.keras.layers.RandomRotation(factor=0.5, fill_mode='reflect', interpolation='bilinear')
output_data = rotation_layer(input_data)