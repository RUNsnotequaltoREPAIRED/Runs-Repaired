import numpy as np
import tensorflow as tf

x = np.array([np.inf, -np.inf, np.inf, -np.inf, np.inf, np.inf, -np.inf, np.inf])
y = tf.experimental.numpy.isposinf(x)
print(y)