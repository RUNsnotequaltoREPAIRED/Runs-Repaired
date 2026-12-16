"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.MeanSquaredError
tf.keras.losses.MeanSquaredError(reduction='sum_over_batch_size', name='mean_squared_error')
"""
import numpy as np
import tensorflow as tf

x = np.random.rand(10, 1)
y = np.random.rand(10, 1)
loss = tf.keras.losses.MeanSquaredError(reduction='sum_over_batch_size', name='mean_squared_error')
result = loss(x, y)
print(result)