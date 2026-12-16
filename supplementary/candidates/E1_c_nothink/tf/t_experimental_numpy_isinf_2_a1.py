# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
x = tf.constant(np.array([1, 2, 3, np.inf, 5, 6, 7, np.nan, 9, 10]), dtype=tf.float64)

# Task 3: Call the API tf.experimental.numpy.isinf
tf.experimental.numpy.isinf(x)