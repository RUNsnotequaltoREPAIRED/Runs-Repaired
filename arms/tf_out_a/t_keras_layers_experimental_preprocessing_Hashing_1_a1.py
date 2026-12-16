'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Hashing
tf.keras.layers.Hashing(num_bins, mask_value=None, salt=None, **kwargs)
'''
import tensorflow as tf

input_data = tf.constant(['dog', 'cat', 'chicken', 'dog', 'cat', 'dog', 'cat', 'chicken'])
hashing_layer = tf.keras.layers.Hashing(num_bins=10)
output = hashing_layer(input_data)
print(output)