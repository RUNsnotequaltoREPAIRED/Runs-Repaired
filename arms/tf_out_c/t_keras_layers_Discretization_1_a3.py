'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Discretization
tf.keras.layers.Discretization(bin_boundaries=None,num_bins=None,epsilon=0.01,**kwargs)
'''
import tensorflow as tf

input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)
discretization = tf.keras.layers.Discretization(num_bins=4)
discretization.adapt(input_data)
output = discretization(input_data)
print(output)