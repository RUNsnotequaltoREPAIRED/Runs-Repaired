import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print(tf.__version__)

# Task 2: Generate input data
x = np.random.uniform(0, 1, (10, 1))

# Task 3: Call the API tf.keras.layers.Discretization
# tf.keras.layers.Discretization(bin_boundaries=None, num_bins=None, epsilon=0.01, **kwargs)
discretization = tf.keras.layers.Discretization(
    bin_boundaries=[0.25, 0.5, 0.75],
    epsilon=0.01
)

y = discretization(x)
print(y.numpy())