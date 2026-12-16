"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_absolute_percentage_error
tf.keras.losses.mean_absolute_percentage_error(y_true,y_pred)
"""
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred)