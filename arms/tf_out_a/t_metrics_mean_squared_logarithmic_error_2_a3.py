# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
y_true = tf.constant([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
y_pred = tf.constant([[0.9, 0.05, 0.05], [0.5, 0.89, 0.6]])

# Task 3: Call the API tf.metrics.mean_squared_logarithmic_error
# (replaced with the class-based metric, which is callable on (y_true, y_pred))
mean_squared_logarithmic_error = tf.keras.metrics.MeanSquaredLogarithmicError()(y_true, y_pred)

print(mean_squared_logarithmic_error)