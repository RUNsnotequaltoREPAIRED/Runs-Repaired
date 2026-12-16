"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.log_cosh
tf.keras.metrics.log_cosh(y_true,y_pred)
"""
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
log_cosh = tf.keras.metrics.logcosh(y_true, y_pred)