"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_absolute_error
tf.keras.losses.mean_absolute_error(y_true,y_pred)
"""
y_true = np.random.randn(1, 10)
y_pred = np.random.randn(1, 10)
mae = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)