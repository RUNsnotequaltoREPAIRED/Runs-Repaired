"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomCrop
tf.keras.layers.RandomCrop(height, width, seed=None, **kwargs)
"""
import tensorflow as tf

input_data = tf.random.normal([1, 4, 4, 3])
crop_layer = tf.keras.layers.RandomCrop(height=2, width=2)
output_data = crop_layer(input_data)