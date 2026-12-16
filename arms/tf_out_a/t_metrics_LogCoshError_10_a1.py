import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.x
# Task 2: Generate input data (float dtype to avoid int64 conversion issues)
x = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]], dtype=np.float32)
y = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]], dtype=np.float32)

# Task 3: Call the API tf.metrics.LogCoshError
m = tf.metrics.LogCoshError(name='logcosh', dtype=tf.float32)
m.update_state(x, y)
print('LogCoshError result:', m.result().numpy())