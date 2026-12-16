import numpy as np
import tensorflow as tf

input_data = np.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
layer = tf.keras.layers.IntegerLookup()
layer.adapt(input_data)
output = layer(input_data)
print(output)