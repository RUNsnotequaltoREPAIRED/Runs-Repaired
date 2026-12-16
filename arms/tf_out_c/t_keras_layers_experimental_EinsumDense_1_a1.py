"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.EinsumDense
tf.keras.layers.experimental.EinsumDense(equation,output_shape,activation=None,bias_axes=None,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,activity_regularizer=None,kernel_constraint=None,bias_constraint=None,**kwargs)
"""
inputs = tf.random.uniform((32, 20))
einsum_dense = tf.keras.layers.EinsumDense('ij,jk->ik', output_shape=(20, 20))
output = einsum_dense(inputs)
einsum_dense = tf.keras.layers.EinsumDense('ij,jk->ik', output_shape=(20, 20), bias_initializer='ones')
output = einsum_dense(inputs)