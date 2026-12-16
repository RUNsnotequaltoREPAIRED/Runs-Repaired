"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Discretization
tf.keras.layers.Discretization(bin_boundaries=None, num_bins=None, epsilon=0.01, **kwargs)
"""
import numpy as np
import tensorflow as tf

num_samples = 100
num_features = 1
num_bins = 4
data = np.random.rand(num_samples, num_features)

discretization_layer = tf.keras.layers.Discretization(num_bins=num_bins)
discretization_layer.adapt(data)
discretized_data = discretization_layer(data)

discretization_layer = tf.keras.layers.Discretization(num_bins=num_bins)
discretization_layer.adapt(data)
model = tf.keras.Sequential([tf.keras.layers.Input(shape=(num_features,)), discretization_layer])

print(discretized_data)
print(model(data))