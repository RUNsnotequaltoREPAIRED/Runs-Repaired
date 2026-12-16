"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_absolute_error
tf.metrics.mean_absolute_error(y_true,y_pred)
"""
import tensorflow as tf
import numpy as np

print(tf.__version__)
y_true = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
y_pred = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
mae = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
print(mae)