# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the APIs for mean absolute error and mean squared error
import numpy as np
import tensorflow as tf

y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

mae = tf.keras.losses.mean_absolute_error(y_true, y_pred)
print("Mean Absolute Error:", mae.numpy())

mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
print("Mean Squared Error:", mse.numpy())