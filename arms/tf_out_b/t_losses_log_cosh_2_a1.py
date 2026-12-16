"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.log_cosh
tf.losses.log_cosh(y_true,y_pred)
"""
y_true = tf.constant([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
y_pred = tf.constant([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
loss = tf.losses.logcosh(y_true, y_pred)