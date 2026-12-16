"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.log_cosh
tf.keras.losses.log_cosh(y_true,y_pred)
"""
import tensorflow as tf

y_true = tf.constant([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
y_pred = tf.constant([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
loss = tf.keras.losses.logcosh(y_true, y_pred)
print(loss)