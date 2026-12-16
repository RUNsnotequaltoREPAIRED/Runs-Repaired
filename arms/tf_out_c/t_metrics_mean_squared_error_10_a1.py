"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_squared_error
tf.metrics.mean_squared_error(y_true,y_pred)
"""
y_true = tf.constant([1, 0, 1, 0], shape=[2, 2])
y_pred = tf.constant([1, 1, 1, 0], shape=[2, 2])
mse = tf.metrics.MeanSquaredError()(y_true, y_pred)