"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.LogCoshError
tf.metrics.LogCoshError(name='logcosh',dtype=None)
"""
import numpy as np
import tensorflow as tf

x = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]])
y = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]])
m = tf.metrics.LogCoshError(dtype=tf.float64)
m.update_state(x, y)