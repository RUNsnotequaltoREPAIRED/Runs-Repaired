import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print("TensorFlow version:", tf.__version__)

# Task 2: Generate input data
# Task 3: Call the API mean_absolute_error
y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
mae = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
print("mean_absolute_error:", float(mae))

# Task 2: Generate input data
# Task 3: Call the API mean_squared_error
y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
mse = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
print("mean_squared_error:", float(mse))