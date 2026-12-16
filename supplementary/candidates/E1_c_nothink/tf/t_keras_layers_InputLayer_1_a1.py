import tensorflow as tf

input_data = tf.random.normal(shape=[2, 3])
input_layer = tf.keras.layers.InputLayer(input_shape=[3])
output = input_layer(input_data)