"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanAbsoluteError
tf.losses.MeanAbsoluteError(reduction=losses_utils.ReductionV2.AUTO,name='mean_absolute_error')
"""
x = tf.random.normal([4, 10])
w = tf.random.normal([10, 3])
b = tf.random.normal([3])
y_predict = tf.matmul(x, w) + b
y_true = tf.random.normal([4, 3])
mae = tf.losses.MeanAbsoluteError(name='mean_absolute_error')
loss = mae(y_true, y_predict)