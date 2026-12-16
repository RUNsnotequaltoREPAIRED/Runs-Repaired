"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API mean_absolute_percentage_error
"""
import tensorflow as tf
import numpy as np

y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

result = tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred)
print(result)