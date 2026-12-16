import tensorflow as tf
import numpy as np

print(tf.__version__)

input_data = np.random.rand(2, 3, 4)
layer = tf.keras.layers.EinsumDense(equation='abc,bdc->ad', output_shape=(2, 3))
output = layer(input_data)
print(output)