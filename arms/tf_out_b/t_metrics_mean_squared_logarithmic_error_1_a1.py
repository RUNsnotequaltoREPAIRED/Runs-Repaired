"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.mean_squared_logarithmic_error
tf.metrics.mean_squared_logarithmic_error(y_true,y_pred)
"""
y_true = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
y_pred = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
mse = tf.metrics.MeanSquaredLogarithmicError()(y_true, y_pred)