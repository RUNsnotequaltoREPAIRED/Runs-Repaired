"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.experimental.numpy.isposinf
tf.experimental.numpy.isposinf(x)
"""
import tensorflow as tf
import numpy as np

x = np.array([np.inf, -np.inf, np.inf, -np.inf, np.inf, np.inf, -np.inf, np.inf])
y = tf.experimental.numpy.isposinf(x)
print(y)