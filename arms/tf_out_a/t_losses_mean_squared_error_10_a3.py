"""Task 1: import TensorFlow 2.x
Task 2: Generate input data
Task 3: Compute the mean squared error loss
"""
import tensorflow as tf

y_true = tf.constant([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=tf.float32)
y_pred = tf.constant([2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype=tf.float32)
loss = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
print(loss)