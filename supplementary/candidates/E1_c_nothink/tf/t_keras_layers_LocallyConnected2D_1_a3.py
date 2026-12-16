```python
"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.LocallyConnected2D
tf.keras.layers.LocallyConnected2D(filters,kernel_size,strides=(1,1),padding='valid',data_format=None,activation=None,use_bias=True,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,activity_regularizer=None,kernel_constraint=None,bias_constraint=None,implementation=1,**kwargs)
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LocallyConnected2D

data = np.random.random((1, 4, 4, 1))
x = LocallyConnected2D(1, 2, strides=2, padding='valid', use_bias=False, data_format='channels_last')(data)
print(x.shape)