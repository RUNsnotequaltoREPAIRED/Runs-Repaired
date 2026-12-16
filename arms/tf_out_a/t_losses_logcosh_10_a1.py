"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.LogCosh
"""
import tensorflow as tf

y_true = tf.constant([[1, 1, 1], [1, 1, 1]], dtype=tf.float32)
y_pred = tf.constant([[0, 1, 0], [0, 1, 0]], dtype=tf.float32)
loss = tf.losses.LogCosh(reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='log_cosh')
result = loss(y_true, y_pred)
print("LogCosh loss:", result.numpy())