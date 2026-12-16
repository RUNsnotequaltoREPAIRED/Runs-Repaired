"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.RandomTranslation
tf.keras.layers.RandomTranslation(height_factor,width_factor,fill_mode='reflect',interpolation='bilinear',seed=None,fill_value=0.0,**kwargs)
"""
import tensorflow as tf

input_data = tf.random.uniform(shape=[1, 2, 2, 3])
layer = tf.keras.layers.RandomTranslation(height_factor=0.5, width_factor=0.5)
output_data = layer(input_data)
print(output_data)