import numpy as np
import tensorflow as tf

input_data = np.random.random((1, 3, 3, 1))
output = tf.keras.layers.Resizing(height=2, width=2, interpolation='bilinear', crop_to_aspect_ratio=False)(input_data)
print(output)