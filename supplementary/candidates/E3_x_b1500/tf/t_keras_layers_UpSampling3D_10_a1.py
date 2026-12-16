import numpy as np
import tensorflow as tf

input_data = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[10, 11, 12], [13, 14, 15], [16, 17, 18]]], dtype='float32')
input_data = input_data.reshape(1, 2, 3, 3, 1)
upsampling_layer = tf.keras.layers.UpSampling3D(size=(2, 2, 2))
output = upsampling_layer(input_data)
print(output.shape)
print(output)