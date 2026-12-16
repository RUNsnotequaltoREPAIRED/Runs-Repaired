"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.initializers.deserialize
tf.keras.initializers.deserialize(config,custom_objects=None)
"""
import tensorflow as tf
import numpy as np

input_data = np.array([[1, 2, 3], [4, 5, 6]])
initializer = tf.keras.initializers.deserialize({'class_name': 'Zeros', 'config': {}})