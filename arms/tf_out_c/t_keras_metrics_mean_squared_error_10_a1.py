"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_squared_error
tf.keras.metrics.mean_squared_error(y_true,y_pred)
"""
y_true = np.array([1, 0, 1, 1])
y_pred = np.array([0, 0, 1, 1])
mse = tf.keras.metrics.MeanSquaredError()(y_true, y_pred)