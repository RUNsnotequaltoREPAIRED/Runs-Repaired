"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomZoom
tf.keras.layers.experimental.preprocessing.RandomZoom(height_factor,width_factor=None,fill_mode='reflect',interpolation='bilinear',seed=None,fill_value=0.0,**kwargs)
"""
import numpy as np
import tensorflow as tf

x = np.random.randint(0, 256, (1, 4, 4, 1))
x = tf.constant(x, dtype=tf.float32)
random_zoom = tf.keras.layers.RandomZoom(height_factor=0.5, width_factor=0.5)
output = random_zoom(x)
print(output)