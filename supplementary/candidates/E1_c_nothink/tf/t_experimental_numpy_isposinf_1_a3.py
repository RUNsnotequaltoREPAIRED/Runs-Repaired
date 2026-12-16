# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
x = np.array([np.inf, -np.inf, np.PINF, -np.inf, np.PINF, np.inf, -np.inf, np.PINF])

# Task 3: Call the API tf.experimental.numpy.isposinf
y = tf.experimental.numpy.isposinf(x)