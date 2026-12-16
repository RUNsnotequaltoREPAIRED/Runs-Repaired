'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.RaggedTensorSpec
tf.RaggedTensorSpec(shape=None,dtype=tf.dtypes.float32,ragged_rank=None,row_splits_dtype=tf.dtypes.int64,flat_values_spec=None)
'''
import numpy as np
import tensorflow as tf

input_data = [[1, 2, 3], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5]]
ragged_tensor_spec = tf.RaggedTensorSpec(shape=None, dtype=tf.dtypes.float32, ragged_rank=1, row_splits_dtype=tf.dtypes.int64, flat_values_spec=None)
ragged_tensor = tf.ragged.constant(input_data)