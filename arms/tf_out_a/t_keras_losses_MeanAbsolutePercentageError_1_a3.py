"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanAbsolutePercentageError
tf.keras.losses.MeanAbsolutePercentageError(reduction='sum_over_batch_size', name='mean_absolute_percentage_error')
"""
import numpy as np
import tensorflow as tf

y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
loss = tf.keras.losses.MeanAbsolutePercentageError(reduction='sum_over_batch_size', name='mean_absolute_percentage_error')
result = loss(y_true, y_pred)
print(float(result))