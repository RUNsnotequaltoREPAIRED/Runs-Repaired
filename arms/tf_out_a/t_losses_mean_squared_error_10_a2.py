"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_squared_error
tf.losses.mean_squared_error(y_true, y_pred)
"""
import tensorflow as tf

y_true = tf.constant([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
y_pred = tf.constant([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
loss = tf.keras.losses.mean_squared_error(y_true, y_pred)
print("Mean Squared Error Loss:", loss)