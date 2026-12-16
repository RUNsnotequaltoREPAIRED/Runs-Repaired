import tensorflow as tf

"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.metrics.MeanSquaredError\ntf.metrics.MeanSquaredError(name='mean_squared_error',dtype=None)\n"
input_data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
mse = tf.keras.metrics.MeanSquaredError()
result = mse.update_state(input_data, input_data)
mse.reset_state()
result = mse.result()
result = mse.result()
print(result)