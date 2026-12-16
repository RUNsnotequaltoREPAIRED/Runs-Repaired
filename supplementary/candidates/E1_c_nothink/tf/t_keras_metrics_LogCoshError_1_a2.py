# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
y_true = [1, 2, 3, 4, 5]
y_pred = [1, 2, 3, 4, 5]

# Task 3: Call the API tf.keras.metrics.LogCoshError
logcosh = tf.keras.metrics.LogCoshError(name='logcosh', dtype=None)
logcosh.update_state(y_true, y_pred)