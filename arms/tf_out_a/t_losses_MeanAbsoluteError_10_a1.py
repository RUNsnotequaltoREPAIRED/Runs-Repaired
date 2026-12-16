"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanAbsoluteError
tf.losses.MeanAbsoluteError(reduction='sum_over_batch_size', name='mean_absolute_error')
"""
import tensorflow as tf

x = tf.random.normal([4, 10])
w = tf.random.normal([10, 3])
b = tf.random.normal([3])
y_predict = (tf.matmul(x, w) + b)
y_true = tf.random.normal([4, 3])
mae = tf.losses.MeanAbsoluteError(reduction='sum_over_batch_size', name='mean_absolute_error')
loss = mae(y_true, y_predict)
print(loss)