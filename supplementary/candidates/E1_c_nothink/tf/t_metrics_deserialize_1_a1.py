# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
input_data = np.random.rand(100, 1)
config = {'class_name': 'Mean', 'config': {'dtype': 'float32', 'name': 'mean'}}

# Task 3: Call the API tf.metrics.deserialize
mean = tf.metrics.deserialize(config, custom_objects=None)
mean.update_state(input_data)
mean.reset_state()