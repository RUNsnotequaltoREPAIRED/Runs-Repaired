input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)
discretization = tf.keras.layers.Discretization(bin_boundaries=[25, 50, 75], num_bins=None, epsilon=0.01)
output = discretization(input_data)