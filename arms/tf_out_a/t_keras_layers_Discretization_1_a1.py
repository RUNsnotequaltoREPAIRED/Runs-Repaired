# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)

# Task 3: Call the API tf.keras.layers.Discretization
discretization = tf.keras.layers.Discretization(bin_boundaries=None, num_bins=4, epsilon=0.01)
discretization.adapt(input_data)
output = discretization(input_data)
print(output)