import numpy as np
import tensorflow as tf

# Task 2: Generate input data
input_data = np.random.random((3, 5, 5, 3))

# Task 3: Call the API tf.keras.layers.RandomZoom
layer = tf.keras.layers.RandomZoom(height_factor=0.5, width_factor=0.5, fill_mode='reflect', interpolation='bilinear', seed=None, fill_value=0.0)
output = layer(tf.convert_to_tensor(input_data))
print(output)