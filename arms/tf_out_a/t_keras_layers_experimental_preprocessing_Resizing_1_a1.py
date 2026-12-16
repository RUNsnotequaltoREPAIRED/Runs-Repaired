"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Resizing
tf.keras.layers.experimental.preprocessing.Resizing(height,width,interpolation='bilinear',crop_to_aspect_ratio=False,**kwargs)
"""
import numpy as np
import tensorflow as tf

input_data = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=np.float32)
input_data = input_data.reshape((1, 4, 4, 1))
resize_layer = tf.keras.layers.Resizing(height=2, width=2, interpolation='bilinear', crop_to_aspect_ratio=False)
output_data = resize_layer(input_data)
print(output_data)