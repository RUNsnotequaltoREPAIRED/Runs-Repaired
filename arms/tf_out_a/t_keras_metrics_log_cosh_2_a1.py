'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.logcosh
tf.keras.metrics.logcosh(y_true,y_pred)
'''
import tensorflow as tf
y_true = tf.constant([[1, 1, 1], [0, 0, 0]], dtype=tf.float32)
y_pred = tf.constant([[0, 0, 0], [1, 1, 1]], dtype=tf.float32)
log_cosh_loss = tf.keras.metrics.logcosh(y_true, y_pred)