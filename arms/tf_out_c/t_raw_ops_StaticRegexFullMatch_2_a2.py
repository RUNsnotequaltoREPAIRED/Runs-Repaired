'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.raw_ops.StaticRegexFullMatch\ntf.raw_ops.StaticRegexFullMatch(input,pattern,name=None)\n'
import tensorflow as tf
import numpy as np
input_data = np.array([['abc', 'abc'], ['abc', 'ab'], ['abc', 'abcd']], dtype=str)
input_data = tf.convert_to_tensor(input_data, name='input')
result = tf.raw_ops.StaticRegexFullMatch(input=input_data, pattern='ab*c')