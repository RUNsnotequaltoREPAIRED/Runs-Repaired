"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_squared_error
tf.losses.mean_squared_error(y_true,y_pred)
"""
y_true = np.array([1, 2, 3, 4, 5])
y_pred = np.array([1, 2, 3, 4, 5])
loss = tf.losses.MeanSquaredError()(y_true, y_pred)
loss = tf.losses.MeanSquaredError()(y_true, y_pred)