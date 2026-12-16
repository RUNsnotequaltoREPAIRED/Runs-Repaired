"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_absolute_percentage_error
tf.keras.metrics.mean_absolute_percentage_error(y_true,y_pred)
"""
y_true = [0.0, 1.0, 1.0, 0.0]
y_pred = [0.0, 1.0, 0.0, 0.0]
mape = tf.keras.metrics.MeanAbsolutePercentageError()(y_true, y_pred)