"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the mean squared error API
"""
import numpy as np
import tensorflow as tf

y_true = np.array([1, 0, 1, 1])
y_pred = np.array([0, 0, 1, 1])
mse = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
print("mse:", mse)