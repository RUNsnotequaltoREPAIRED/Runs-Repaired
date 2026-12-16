'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.KLDivergence
tf.keras.metrics.KLDivergence()(y_true, y_pred)
'''
import tensorflow as tf

y_true = tf.constant([[1, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=tf.float32)
y_pred = tf.constant([[1, 0, 1], [1, 0, 1], [0, 0, 0]], dtype=tf.float32)
kl_divergence = tf.keras.metrics.KLDivergence()(y_true, y_pred)
print(kl_divergence)