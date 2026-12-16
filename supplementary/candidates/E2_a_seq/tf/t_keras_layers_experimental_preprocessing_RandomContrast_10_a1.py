"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomContrast
tf.keras.layers.RandomContrast(factor, seed=None, **kwargs)
"""
import numpy as np
import tensorflow as tf

input_data = np.random.random((1, 32, 32, 3)).astype(np.float32)
contrast = tf.keras.layers.RandomContrast(factor=0.3, seed=1)
contrast_output = contrast(input_data)
print(contrast_output.shape)