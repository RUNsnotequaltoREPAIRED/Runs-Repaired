# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
input_data = np.array(['   Hello World!  ', '   Hello TensorFlow!  '], dtype=np.str_)
output_data = tf.raw_ops.StringStrip(input=input_data)