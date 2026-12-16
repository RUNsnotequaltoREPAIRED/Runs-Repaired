import tensorflow as tf

indices = tf.constant([[3, 2], [4, 5]], dtype=tf.int64)
values = tf.constant([1.0, 2.0], dtype=tf.float32)
dense_shape = tf.constant([7, 9], dtype=tf.int64)
default_value = tf.constant(0.0, dtype=tf.float32)
output = tf.raw_ops.SparseFillEmptyRows(indices=indices, values=values, dense_shape=dense_shape, default_value=default_value)
print(output)