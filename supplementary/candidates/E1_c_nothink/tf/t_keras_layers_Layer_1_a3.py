import numpy as np
import tensorflow as tf

inputs = np.random.random([32, 10, 8]).astype(np.float32)


class MyLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return inputs


layer = MyLayer(trainable=True, name='my_layer', dtype=tf.float32)
outputs = layer(inputs)
print(outputs.shape)