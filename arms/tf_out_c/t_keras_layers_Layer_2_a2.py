'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.Layer
tf.keras.layers.Layer(trainable=True,name=None,dtype=None,dynamic=False,**kwargs)
'''
import tensorflow as tf
x = tf.ones((2, 2))
layer = tf.keras.layers.Layer(trainable=True, name='test', dtype=tf.float32)
y = layer(x)
layer.add_weight('weight', shape=(2, 2), initializer='random_normal', dtype=tf.float32)