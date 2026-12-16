import tensorflow as tf
input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)
discretization = tf.keras.layers.Discretization(bin_boundaries=[25, 50, 75])
output = discretization(input_data)