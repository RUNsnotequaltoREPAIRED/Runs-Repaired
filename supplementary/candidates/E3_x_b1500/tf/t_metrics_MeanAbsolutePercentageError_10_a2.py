"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.MeanAbsolutePercentageError
tf.keras.metrics.MeanAbsolutePercentageError(name='mean_absolute_percentage_error', dtype=None)
"""
import tensorflow as tf

y_true = tf.constant([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
mape = tf.keras.metrics.MeanAbsolutePercentageError()
update_op = mape.update_state(y_true, y_pred)
result = mape.result()
reset_op = mape.reset_state()

print("MAPE result:", result.numpy())