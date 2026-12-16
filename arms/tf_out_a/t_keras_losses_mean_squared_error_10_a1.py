"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanSquaredError
"""
import numpy as np
import tensorflow as tf

x_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
y_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
loss = tf.keras.losses.MeanSquaredError()(y_data, x_data)
print(loss)