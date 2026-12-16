import numpy as np
import tensorflow as tf
from tensorflow.keras import losses_utils

# Task 1: import TensorFlow
# Task 2: Generate input data
y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# Task 3: Call the API tf.keras.losses.MeanAbsolutePercentageError
# tf.keras.losses.MeanAbsolutePercentageError(reduction='sum_over_batch_size', name='mean_absolute_percentage_error')
loss = tf.keras.losses.MeanAbsolutePercentageError(reduction='sum_over_batch_size', name='mean_absolute_percentage_error')
result = loss(y_true, y_pred)
print(result.numpy())