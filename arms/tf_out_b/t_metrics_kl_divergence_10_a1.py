"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.kl_divergence
tf.metrics.kl_divergence(y_true,y_pred)
"""
y_true = tf.random.uniform([4, 10], dtype=tf.float32)
y_pred = tf.random.uniform([4, 10], dtype=tf.float32)
loss = tf.metrics.KLDivergence()(y_true, y_pred)
'\nTask 4: Call the API tf.metrics.mean_squared_error\ntf.metrics.mean_squared_error(y_true,y_pred)\n'
loss = tf.metrics.mean_squared_error(y_true, y_pred)