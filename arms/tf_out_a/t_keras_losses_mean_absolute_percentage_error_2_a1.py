# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
y_true = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
y_pred = np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]])

# Task 3: Call the API tf.keras.losses.MeanAbsolutePercentageError
loss = tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred)
print(loss)