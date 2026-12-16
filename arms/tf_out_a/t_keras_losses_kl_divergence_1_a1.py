"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.KLDivergence
tf.keras.losses.KLDivergence()(y_true, y_pred)
"""
import tensorflow as tf
import numpy as np

tf.__version__
y_true = np.array([[0.0, 1.0], [1.0, 0.0]])
y_pred = np.array([[0.75, 0.25], [0.25, 0.75]])
result = tf.keras.losses.KLDivergence()(y_true, y_pred)
print(result)