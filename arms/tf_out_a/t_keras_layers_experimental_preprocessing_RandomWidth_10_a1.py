# Task 1: import TensorFlow 2.x
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform([2, 3, 3, 3])

# Task 3: Call the API tf.keras.layers.RandomWidth
# tf.keras.layers.RandomWidth(factor, interpolation='bilinear', seed=None, **kwargs)
layer = tf.keras.layers.RandomWidth(factor=0.5)
output = layer(input_data)
print(output.shape)

layer = tf.keras.layers.RandomWidth(factor=0.5, interpolation='nearest')
output = layer(input_data)
print(output.shape)