import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print(tf.__version__)

# Task 2: Generate input data
y_true = np.array([1, 0, 1, 1])
y_pred = np.array([0, 0, 1, 1])

# Task 3: Compute mean squared error
mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
print(mse)