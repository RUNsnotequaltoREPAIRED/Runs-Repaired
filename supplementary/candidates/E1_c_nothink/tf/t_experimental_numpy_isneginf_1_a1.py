# Task 1: import TensorFlow 2.10.0
import numpy as np
import tensorflow as tf

# Task 2: Generate input data
# Task 3: Call the API tf.experimental.numpy.isneginf
# tf.experimental.numpy.isneginf(x)
x = tf.constant([-np.inf, np.inf, np.nan, -1.0, 1.0, 0.0])
y = tf.experimental.numpy.isneginf(x)
print(y)