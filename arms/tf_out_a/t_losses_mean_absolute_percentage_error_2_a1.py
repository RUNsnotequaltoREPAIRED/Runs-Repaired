# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
x_data = np.linspace(-1, 1, 100)
y_data = ((2 * x_data) + 1.0) + (np.random.randn(*x_data.shape) * 0.4)
y_true = tf.constant(y_data, dtype=tf.float32)
y_pred = tf.constant(x_data, dtype=tf.float32)

# Task 3: Call the API tf.losses.mean_absolute_percentage_error
loss = tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred)
print(loss.numpy())