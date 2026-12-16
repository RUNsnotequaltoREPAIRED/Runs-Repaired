# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.normal([2, 3])

# Task 3: Call the API tf.keras.layers.deserialize
config = {'class_name': 'Dense', 'config': {'activation': 'relu', 'units': 4, 'kernel_initializer': {'class_name': 'VarianceScaling', 'config': {'scale': 2.0, 'mode': 'fan_in', 'distribution': 'uniform'}}}}
layer = tf.keras.layers.deserialize(config, custom_objects={'Dense': tf.keras.layers.Dense})
output = layer(input_data)
print(output.shape)