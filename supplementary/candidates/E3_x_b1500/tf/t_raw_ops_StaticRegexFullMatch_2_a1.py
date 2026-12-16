import numpy as np
import tensorflow as tf

'\nTask 1: import TensorFlow\nTask 2: Generate input data\nTask 3: Call the API tf.raw_ops.StaticRegexFullMatch\ntf.raw_ops.StaticRegexFullMatch(input,pattern,name=None)\n'
input_data = np.array([['abc', 'abc'], ['abc', 'ab'], ['abc', 'abcd']], dtype=np.str_)
input_data = tf.convert_to_tensor(input_data, name='input')
result = tf.raw_ops.StaticRegexFullMatch(input=input_data, pattern='ab*c')