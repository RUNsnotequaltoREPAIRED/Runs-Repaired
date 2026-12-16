"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.kl_divergence
tf.losses.kl_divergence(y_true,y_pred)
"""
y_true = np.random.randn(10, 1)
y_pred = np.random.randn(10, 1)
kl = tf.losses.KLDivergence()(y_true, y_pred)