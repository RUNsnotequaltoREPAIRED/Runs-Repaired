"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_absolute_percentage_error
tf.keras.losses.mean_absolute_percentage_error(y_true,y_pred)
"""
y_true = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
y_pred = np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]])
loss = tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred)