import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
input_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
# Task 3: Call the API tf.keras.metrics.MeanTensor
mean_tensor = tf.keras.metrics.Mean(name='mean_tensor')
mean_tensor.update_state(input_data)