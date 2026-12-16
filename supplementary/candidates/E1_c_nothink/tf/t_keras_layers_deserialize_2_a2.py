import tensorflow as tf

input_data = tf.random.normal([2, 3])
config = {'class_name': 'Dense', 'config': {'activation': 'relu', 'units': 4, 'kernel_initializer': {'class_name': 'VarianceScaling', 'config': {'scale': 2.0, 'mode': 'fan_in', 'distribution': 'uniform'}}}}
layer = tf.keras.layers.deserialize(config, custom_objects={'Dense': tf.keras.layers.Dense})
output = layer(input_data)