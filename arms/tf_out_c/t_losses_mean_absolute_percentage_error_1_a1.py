"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_absolute_percentage_error
tf.losses.mean_absolute_percentage_error(y_true,y_pred)
"""
y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
result = tf.losses.MeanAbsolutePercentageError()(y_true, y_pred)