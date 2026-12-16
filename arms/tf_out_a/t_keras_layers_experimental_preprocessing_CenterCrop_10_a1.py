# Task 1: import TensorFlow
import tensorflow as tf
# Task 2: Generate input data
input_data = tf.random.normal([2, 30, 30, 3])
# Task 3: Call the API tf.keras.layers.CenterCrop
# tf.keras.layers.CenterCrop(height, width, **kwargs)
center_crop = tf.keras.layers.CenterCrop(height=20, width=20)
output_data = center_crop(input_data)
print(output_data.shape)