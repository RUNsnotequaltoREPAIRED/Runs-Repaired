input_data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
mse = tf.metrics.MeanSquaredError()
result = mse.update_state(input_data, input_data)
mse.reset_state()
result = mse.result()
result = mse.result()