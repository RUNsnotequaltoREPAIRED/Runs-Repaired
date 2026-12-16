import numpy as np
import tensorflow as tf

x = np.random.uniform(0, 1, (10, 1))
discretization = tf.keras.layers.Discretization(num_bins=3)
y = discretization(x)
print(y)