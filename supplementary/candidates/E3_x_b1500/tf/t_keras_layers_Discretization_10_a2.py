'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Discretization
tf.keras.layers.Discretization(bin_boundaries=[0.25, 0.5, 0.75], epsilon=0.01)
'''
import numpy as np
import tensorflow as tf

np.random.seed(0)
x = np.random.uniform(0, 1, (10, 1))
discretization = tf.keras.layers.Discretization(bin_boundaries=[0.25, 0.5, 0.75], epsilon=0.01)
y = discretization(x)
print(y.numpy())