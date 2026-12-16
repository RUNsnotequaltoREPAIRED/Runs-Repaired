"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.experimental.numpy.isposinf
tf.experimental.numpy.isposinf(x)
"""
import numpy as np
import tensorflow as tf

x = np.array([np.inf, -np.inf, np.inf, -np.inf, np.inf, np.inf, -np.inf, np.inf])
y = tf.experimental.numpy.isposinf(x)