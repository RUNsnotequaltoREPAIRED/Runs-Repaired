"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.kl_divergence
tf.keras.metrics.kl_divergence(y_true,y_pred)
"""
y_true = np.random.randint(0, 2, size=(10, 2))
y_pred = np.random.rand(10, 2)
loss = tf.keras.metrics.KLDivergence()(y_true, y_pred)