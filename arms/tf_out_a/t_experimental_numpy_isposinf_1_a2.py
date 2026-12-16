"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.experimental.numpy.isposinf
tf.experimental.numpy.isposinf(x)
"""
import numpy as np
import tensorflow as tf

x_np = np.array([np.inf, np.NINF, np.PINF, np.NINF, np.PINF, np.inf, np.NINF, np.PINF])
x = tf.constant(x_np, dtype=tf.float64)
y = tf.experimental.numpy.isposinf(x)
print(y)