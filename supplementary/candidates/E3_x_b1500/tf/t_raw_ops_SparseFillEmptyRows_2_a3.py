# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
# Indices have 3 columns (3-D sparse tensor), so dense_shape must have length 3.
indices = tf.constant([[3, 2, 0], [4, 5, 1]], dtype=tf.int64)
values = tf.constant([1.0, 2.0], dtype=tf.float32)
dense_shape = tf.constant([7, 9, 6], dtype=tf.int64)
default_value = tf.constant(0.0, dtype=tf.float32)

# Task 3: Call the API tf.raw_ops.SparseFillEmptyRows
# tf.raw_ops.SparseFillEmptyRows(indices, values, dense_shape, default_value, name=None)
output = tf.raw_ops.SparseFillEmptyRows(
    indices=indices,
    values=values,
    dense_shape=dense_shape,
    default_value=default_value,
)
print(output)