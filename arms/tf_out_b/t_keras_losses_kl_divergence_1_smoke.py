"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.kl_divergence
tf.keras.losses.kl_divergence(y_true,y_pred)
"""
tf.__version__
y_true = np.array([[0.0, 1.0], [1.0, 0.0]])
y_pred = np.array([[0.75, 0.25], [0.25, 0.75]])
tf.keras.losses.KLDivergence()(y_true, y_pred)