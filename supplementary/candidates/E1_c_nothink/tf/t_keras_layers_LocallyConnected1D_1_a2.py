# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform([2, 3, 4])

# Task 3: Call the API tf.keras.layers.LocallyConnected1D
# tf.keras.layers.LocallyConnected1D(filters,kernel_size,strides=1,padding='valid',data_format=None,activation=None,use_bias=True,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,activity_regularizer=None,kernel_constraint=None,bias_constraint=None,implementation=1,**kwargs)
from tensorflow.keras.layers import LocallyConnected1D
layer = LocallyConnected1D(filters=2, kernel_size=3, strides=1, padding='valid', activation=tf.nn.relu)
output_data = layer(input_data)