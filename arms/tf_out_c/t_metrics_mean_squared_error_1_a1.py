"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_squared_error
tf.metrics.mean_squared_error(y_true,y_pred)
"""
tf.__version__
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
tf.metrics.MeanSquaredError()(y_true, y_pred)
'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.metrics.mean_absolute_error\ntf.metrics.mean_absolute_error(y_true,y_pred)\n'
tf.__version__
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])