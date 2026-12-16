import tensorflow as tf

input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)
discretization = tf.keras.layers.Discretization(num_bins=4)
discretization.adapt(input_data)
output = discretization(input_data)
print(output)