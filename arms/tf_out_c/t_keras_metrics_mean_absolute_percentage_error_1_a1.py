"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_absolute_percentage_error
tf.keras.metrics.mean_absolute_percentage_error(y_true,y_pred)
"""
y_true = [1, 0, 0, 1, 0, 1, 1]
y_pred = [0.6, 0.4, 0.1, 0.8, 0.2, 0.9, 0.5]
mape = tf.keras.metrics.MeanAbsolutePercentageError()(y_true, y_pred)