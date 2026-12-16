'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Discretization
tf.keras.layers.Discretization(bin_boundaries=None,num_bins=None,epsilon=0.01,**kwargs)
'''
import tensorflow as tf
import numpy as np

x = np.random.uniform(0, 1, (10, 1))
discretization = tf.keras.layers.Discretization(bin_boundaries=[0.5])