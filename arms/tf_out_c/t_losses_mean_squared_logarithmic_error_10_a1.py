"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_squared_logarithmic_error
tf.losses.mean_squared_logarithmic_error(y_true,y_pred)
"""
y_true = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
y_pred = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
loss = tf.losses.MeanSquaredLogarithmicError()(y_true, y_pred)