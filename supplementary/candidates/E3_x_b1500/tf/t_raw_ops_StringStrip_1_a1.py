'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.raw_ops.StringStrip\ntf.raw_ops.StringStrip(input,name=None)\n'
import numpy as np
import tensorflow as tf

input_data = np.array(['   Hello World!  ', '   Hello TensorFlow!  '], dtype=np.str_)
output_data = tf.raw_ops.StringStrip(input=input_data)
print(output_data)