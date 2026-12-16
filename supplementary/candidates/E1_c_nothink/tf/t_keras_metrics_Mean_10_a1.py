"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.Mean
tf.keras.metrics.Mean(name='mean',dtype=None)
"""
import tensorflow as tf

mean = tf.keras.metrics.Mean(name='mean', dtype=None)
y_true = tf.constant([1, 0, 1, 0])
y_pred = tf.constant([1, 1, 1, 0])
mean.update_state(y_true, y_pred)
mean.reset_state()