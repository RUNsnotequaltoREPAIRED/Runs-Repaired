# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.normal(shape=[2, 3])

# Task 3: Call the API tf.keras.layers.InputLayer
# tf.keras.layers.InputLayer(input_shape=None,batch_size=None,dtype=None,input_tensor=None,sparse=None,name=None,ragged=None,type_spec=None,**kwargs)
input_layer = tf.keras.layers.InputLayer(input_shape=[3])
output = input_layer(input_data)