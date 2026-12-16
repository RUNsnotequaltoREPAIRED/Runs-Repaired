# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
y_true = [0.0, 1.0, 1.0, 0.0]
y_pred = [0.0, 1.0, 0.0, 0.0]

# Task 3: Compute mean absolute percentage error
# tf.keras.metrics.mean_absolute_percentage_error was removed in newer Keras versions;
# use the MeanAbsolutePercentageError metric class (or tf.keras.losses.mean_absolute_percentage_error).
mape_metric = tf.keras.metrics.MeanAbsolutePercentageError()
mape = mape_metric(y_true, y_pred)
print(mape.numpy())

mape_fn = tf.keras.losses.mean_absolute_percentage_error(y_true, y_pred)
print(mape_fn.numpy())