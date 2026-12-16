'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Layer
tf.keras.layers.Layer(trainable=True,name=None,dtype=None,dynamic=False,**kwargs)
'''
import numpy as np
import tensorflow as tf


class MyLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, name=None, dtype=None, dynamic=False, **kwargs):
        super().__init__(trainable=trainable, name=name, dtype=dtype, dynamic=dynamic, **kwargs)

    def call(self, inputs):
        return inputs

    def compute_output_shape(self, input_shape):
        return tf.TensorShape(input_shape)


inputs = np.random.random([32, 10, 8]).astype(np.float32)
layer = MyLayer(trainable=True, name='my_layer', dtype=tf.float32)
outputs = layer(inputs)
print(outputs.shape)