import numpy as np
import tensorflow as tf

input_data = np.array(['   Hello World!  ', '   Hello TensorFlow!  '], dtype=np.str_)
output_data = tf.raw_ops.StringStrip(input=input_data)
print(output_data)