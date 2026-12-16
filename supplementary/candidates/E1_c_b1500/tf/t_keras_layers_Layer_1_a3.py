'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Layer
tf.keras.layers.Layer(trainable=True,name=None,dtype=None,dynamic=False,**kwargs)
'''
import numpy as np
import tensorflow as tf

inputs = np.random.random([32, 10, 8]).astype(np.float32)
layer = tf.keras.layers.Layer(trainable=True, name='my_layer', dtype=tf.float32)