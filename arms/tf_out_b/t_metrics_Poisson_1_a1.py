"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.poisson
tf.metrics.poisson(y_true,y_pred)
"""
y_true = [1, 0, 1, 0, 1, 0, 1, 0]
y_pred = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
result = tf.metrics.poisson(y_true, y_pred)
'\nTask 4: Call the API tf.metrics.mean_absolute_error\ntf.metrics.mean_absolute_error(y_true,y_pred)\n'
result = tf.metrics.MeanAbsoluteError()(y_true, y_pred)
'\nTask 5: Call the API tf.metrics.mean_squared_error\ntf.metrics.mean_squared_error(y_true,y_pred)\n'
result = tf.metrics.mean_squared_error(y_true, y_pred)