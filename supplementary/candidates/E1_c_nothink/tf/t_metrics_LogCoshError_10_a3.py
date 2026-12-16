import numpy as np
import tensorflow as tf
from tensorflow import keras

x = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]).astype(np.float64)
y = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]]).astype(np.float64)
m = tf.metrics.LogCoshError()
m.update_state(x, y)
print('LogCoshError result:', float(m.result().numpy()))