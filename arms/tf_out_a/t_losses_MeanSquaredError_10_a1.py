import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print("TensorFlow version:", tf.__version__)

# Task 2: Generate input data
x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([[0], [1], [1], [0]], dtype=np.float32)
y_pred = np.array([[0.1], [0.9], [0.8], [0.2]], dtype=np.float32)

# Task 3: Call the API tf.losses.MeanSquaredError
mse = tf.losses.MeanSquaredError(
    reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='mean_squared_error'
)
loss = mse(y, y_pred)
print("MSE loss:", float(loss))