import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
inputs = np.random.random([32, 10, 8]).astype(np.float32)
# Task 3: Call the API tf.keras.layers.Layer
layer = tf.keras.layers.Layer(trainable=True, name='my_layer', dtype=tf.float32)
layer.build(tf.TensorShape([32, 10, 8]))
outputs = layer.compute_output_shape(tf.TensorShape([32, 10, 8]))