import numpy as np
import tensorflow as tf


class MyLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return inputs


inputs = np.random.random([32, 10, 8]).astype(np.float32)
layer = MyLayer(trainable=True, name='my_layer', dtype=tf.float32)
outputs = layer(inputs)