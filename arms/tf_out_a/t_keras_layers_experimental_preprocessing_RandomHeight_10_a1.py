"Task 1: import TensorFlow"
import tensorflow as tf
import numpy as np

"Task 2: Generate input data"
input_data = np.random.random((5, 224, 224, 3))

"Task 3: Call the API tf.keras.layers.RandomHeight"
layer = tf.keras.layers.RandomHeight(factor=0.5, interpolation='bilinear', seed=None)
output = layer(input_data)
print(output.shape)