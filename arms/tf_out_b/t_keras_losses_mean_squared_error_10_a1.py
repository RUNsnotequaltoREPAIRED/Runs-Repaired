"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_squared_error
tf.keras.losses.mean_squared_error(y_true,y_pred)
"""
x_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
loss = tf.keras.losses.MeanSquaredError()(y_data, x_data)