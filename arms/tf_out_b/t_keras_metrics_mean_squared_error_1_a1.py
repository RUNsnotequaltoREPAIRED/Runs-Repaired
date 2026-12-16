"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_squared_error
tf.keras.metrics.mean_squared_error(y_true,y_pred)
"""
input_data = tf.random.normal(shape=(2, 3))
y_true = tf.constant([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
y_pred = tf.constant([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
mse = tf.keras.metrics.MeanSquaredError()(y_true, y_pred)