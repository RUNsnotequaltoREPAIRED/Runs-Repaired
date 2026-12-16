"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_absolute_error
tf.metrics.mean_absolute_error(y_true,y_pred)
"""
y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
mae = tf.metrics.MeanAbsoluteError()(y_true, y_pred)
'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.metrics.mean_squared_error\ntf.metrics.mean_squared_error(y_true,y_pred)\n'
y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])