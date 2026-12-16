import numpy as np
import tensorflow as tf

input_data = np.array([[1, 2, 3], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=object)
ragged_tensor_spec = tf.RaggedTensorSpec(shape=None, dtype=tf.dtypes.float32, ragged_rank=1, row_splits_dtype=tf.dtypes.int64, flat_values_spec=None)
ragged_tensor = tf.ragged.constant(input_data, dtype=tf.dtypes.float32, ragged_rank=1, row_splits_dtype=tf.dtypes.int64)
print(ragged_tensor)