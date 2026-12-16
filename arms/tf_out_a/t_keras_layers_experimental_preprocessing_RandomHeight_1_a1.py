"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomHeight
tf.keras.layers.RandomHeight(factor, interpolation='bilinear', seed=None, **kwargs)
"""
import numpy as np
import tensorflow as tf

inputs = np.random.random((3, 32, 32, 3)).astype(np.float32)
random_height = tf.keras.layers.RandomHeight(factor=0.5)
outputs = random_height(inputs)
print(outputs.shape)