# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
y_true = np.array([1, 2, 3, 4, 5])
y_pred = np.array([1, 2, 3, 4, 5])

# Task 3: Call the API tf.losses.mean_squared_error
loss = tf.losses.MeanSquaredError()(y_true, y_pred)
print("loss:", loss)