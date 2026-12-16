import tensorflow as tf

inputs = tf.random.uniform((32, 20))
einsum_dense = tf.keras.layers.EinsumDense('ij,jk->ik', output_shape=(20, 20))
output = einsum_dense(inputs)
einsum_dense = tf.keras.layers.EinsumDense('ij,jk->ik', output_shape=(20, 20), bias_initializer='ones')
output = einsum_dense(inputs)