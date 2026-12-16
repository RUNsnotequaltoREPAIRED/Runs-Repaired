"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.kl_divergence
tf.metrics.kl_divergence(y_true,y_pred)
"""
y_true = tf.constant([[1, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=tf.float32)
y_pred = tf.constant([[1, 0, 1], [1, 0, 1], [0, 0, 0]], dtype=tf.float32)
kl_divergence = tf.metrics.KLDivergence()(y_true, y_pred)