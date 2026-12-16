import numpy as np
import tensorflow as tf
input_data = np.random.random((1, 3, 3, 1))
layer = tf.keras.layers.LocallyConnected1D(1, 1)
output = layer(input_data)