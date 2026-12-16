"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_squared_logarithmic_error
tf.losses.mean_squared_logarithmic_error(y_true,y_pred)
"""
tf.compat.v1.enable_eager_execution()
y_true = tf.constant([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.float32)
y_pred = tf.constant([[0.9, 0.1, 0], [0, 0.9, 0.1], [0, 0, 0.9]], dtype=tf.float32)
tf.losses.MeanSquaredLogarithmicError()(y_true, y_pred)