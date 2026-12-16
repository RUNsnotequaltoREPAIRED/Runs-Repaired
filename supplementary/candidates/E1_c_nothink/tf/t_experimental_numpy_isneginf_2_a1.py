"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.experimental.numpy.isneginf
tf.experimental.numpy.isneginf(x)
"""
import tensorflow as tf
import numpy as np
import tensorflow.experimental.numpy as tnp

x = tnp.array([(- np.inf), (- 1), 0, 1, np.inf])
tf.experimental.numpy.isneginf(x)