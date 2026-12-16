import tensorflow as tf
import numpy as np

# Task 1: import TensorFlow
# Task 2: Generate input data
y_true = np.array([1, 2, 3, 4, 5], dtype=np.float32)
y_pred = np.array([1, 2, 3, 4, 5], dtype=np.float32)

# Task 3: Call the API tf.keras.metrics.LogCoshError
logcosh = tf.keras.metrics.LogCoshError(name='logcosh', dtype=None)
logcosh.update_state(y_true, y_pred)
result = logcosh.result()
print('LogCoshError:', result.numpy())
logcosh.reset_state()