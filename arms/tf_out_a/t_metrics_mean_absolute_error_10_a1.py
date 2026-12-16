# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

print(tf.__version__)

# Task 2: Generate input data
y_true = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
y_pred = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])

# Task 3: Call the API to compute mean absolute error
mae = tf.keras.losses.mean_absolute_error(y_true, y_pred)
print(mae)