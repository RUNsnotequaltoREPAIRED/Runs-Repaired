"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_absolute_error
tf.keras.metrics.mean_absolute_error(y_true,y_pred)
"""
x_train = np.random.randn(1000, 1)
y_train = np.random.randn(1000, 1)
x_test = np.random.randn(1000, 1)
y_test = np.random.randn(1000, 1)
mae = tf.keras.metrics.MeanAbsoluteError()(y_train, y_train)