import tensorflow as tf
import numpy as np

print(tf.__version__)

input_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

discretization = tf.keras.layers.Discretization(num_bins=3)
discretization.adapt(input_data)
output = discretization(input_data)

print(output)