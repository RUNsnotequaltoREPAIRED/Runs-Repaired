"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_squared_logarithmic_error
tf.metrics.mean_squared_logarithmic_error(y_true,y_pred)
"""
y_true = tf.constant([[1, 0, 1], [1, 1, 0]])
y_pred = tf.constant([[0.9, 0.05, 0.05], [0.5, 0.89, 0.6]])
mean_squared_logarithmic_error = tf.metrics.MeanSquaredLogarithmicError()(y_true, y_pred)