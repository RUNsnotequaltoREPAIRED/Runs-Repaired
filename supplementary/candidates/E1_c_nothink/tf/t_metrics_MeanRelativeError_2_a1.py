"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.MeanRelativeError
tf.keras.metrics.MeanRelativeError(normalizer,name=None,dtype=None)
"""
import tensorflow as tf

y_true = tf.constant([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
y_pred = tf.constant([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
mre = tf.keras.metrics.MeanRelativeError(normalizer=1.0, name='mre')
mre_result = mre(y_true, y_pred)