import numpy as np
import tensorflow as tf

input_data = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int32)
flip = tf.keras.layers.RandomFlip(mode='horizontal')
result = flip(input_data)
flip = tf.keras.layers.RandomFlip(mode='vertical')
result = flip(input_data)
flip = tf.keras.layers.RandomFlip(mode='horizontal_and_vertical')
result = flip(input_data)