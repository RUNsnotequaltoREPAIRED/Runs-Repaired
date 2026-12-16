"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_squared_logarithmic_error
tf.keras.metrics.mean_squared_logarithmic_error(y_true,y_pred)
"""
import tensorflow as tf

y_true = tf.constant([0.0, 1.0, 1.0, 0.0])
y_pred = tf.constant([1.0, 0.0, 0.0, 1.0])
mse = tf.keras.losses.MeanSquaredLogarithmicError()(y_true, y_pred)
print(mse)