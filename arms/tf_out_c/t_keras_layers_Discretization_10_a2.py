# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
x = np.random.uniform(0, 1, (10, 1))

# Task 3: Call the API tf.keras.layers.Discretization
discretization = tf.keras.layers.Discretization(num_bins=2, epsilon=0.01)
y = discretization(x)
print(y)