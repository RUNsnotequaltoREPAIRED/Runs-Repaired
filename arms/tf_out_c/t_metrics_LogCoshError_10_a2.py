"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.LogCoshError
tf.metrics.LogCoshError(name='logcosh',dtype=None)
"""
import tensorflow as tf
import numpy as np
x = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]], dtype=np.float32)
y = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]], dtype=np.float32)
m = tf.metrics.LogCoshError()
m.update_state(x, y)