"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_squared_logarithmic_error
tf.keras.metrics.mean_squared_logarithmic_error(y_true,y_pred)
"""
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
loss = tf.keras.metrics.MeanSquaredLogarithmicError()(y_true, y_pred)