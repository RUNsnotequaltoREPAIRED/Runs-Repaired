"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.deserialize
tf.metrics.deserialize(config,custom_objects=None)
"""
import numpy as np
import tensorflow as tf

input_data = np.random.rand(100, 1)
config = {'class_name': 'Mean', 'config': {'dtype': 'float32', 'name': 'mean'}}
mean = tf.metrics.deserialize(config)
mean.update_state(input_data)
mean.reset_state()