input_data = tf.random.uniform(shape=(5, 5), minval=0, maxval=100, dtype=tf.int32)
discretization = tf.keras.layers.Discretization(bin_boundaries=[0.0, 25.0, 50.0, 75.0, 100.0])
output = discretization(input_data)