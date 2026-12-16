import numpy as np
import tensorflow as tf

x = np.random.uniform(0, 1, (10, 1))
discretization = tf.keras.layers.Discretization(bin_boundaries=[0.25, 0.5, 0.75], epsilon=0.01)
output = discretization(x)
print(output.numpy())