# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
y_true = [1, 0, 0, 1, 0, 1, 1]
y_pred = [0.6, 0.4, 0.1, 0.8, 0.2, 0.9, 0.5]

# Task 3: Compute mean absolute percentage error
# (tf.keras.metrics.mean_absolute_percentage_error was removed;
#  use the functional loss API with float tensors instead)
y_true_t = tf.convert_to_tensor(y_true, dtype=tf.float32)
y_pred_t = tf.convert_to_tensor(y_pred, dtype=tf.float32)

mape = tf.keras.losses.mean_absolute_percentage_error(y_true_t, y_pred_t)
print(mape)