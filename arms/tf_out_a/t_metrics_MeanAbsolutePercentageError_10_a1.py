# Task 1: import TensorFlow 2.19.0
import tensorflow as tf

# Task 2: Generate input data
y_true = tf.constant([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])

# Task 3: Call the API tf.metrics.MeanAbsolutePercentageError
mape = tf.metrics.MeanAbsolutePercentageError(name='mean_absolute_percentage_error', dtype=None)
update_op = mape.update_state(y_true, y_pred)
result = mape.result()
reset_op = mape.reset_state()