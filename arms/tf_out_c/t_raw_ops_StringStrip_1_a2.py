'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.raw_ops.StringStrip
tf.raw_ops.StringStrip(input,name=None)
'''
import numpy as np
import tensorflow as tf

input_data = np.array(['   Hello World!  ', '   Hello TensorFlow!  '], dtype=str)
output_data = tf.raw_ops.StringStrip(input=input_data)