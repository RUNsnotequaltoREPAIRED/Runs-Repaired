"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.kl_divergence
tf.losses.kl_divergence(y_true,y_pred)
"""
'\nTask 1: import TensorFlow 2.10.0\n'
'\nTask 2: Generate input data\n'
y_true = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
y_pred = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
'\nTask 3: Call the API tf.losses.kl_divergence\ntf.losses.kl_divergence(y_true,y_pred)\n'
y_true = tf.convert_to_tensor(y_true, dtype=tf.float32)
y_pred = tf.convert_to_tensor(y_pred, dtype=tf.float32)
loss = tf.losses.KLDivergence()(y_true, y_pred)