import numpy as np
import tensorflow as tf

"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.raw_ops.StaticRegexFullMatch
tf.raw_ops.StaticRegexFullMatch(input, pattern, name=None)
"""
input_data = np.array([['abc', 'abc'], ['abc', 'ab'], ['abc', 'abcd']], dtype=str)
input_data = tf.convert_to_tensor(input_data, name='input')
result = tf.raw_ops.StaticRegexFullMatch(input=input_data, pattern='ab*c')
print(result)