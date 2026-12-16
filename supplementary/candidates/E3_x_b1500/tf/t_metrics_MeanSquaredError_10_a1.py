import tensorflow as tf

"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.MeanSquaredError
tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)
"""
input_data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
mse = tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)
result = mse.update_state(input_data, input_data)
mse.reset_state()
result = mse.result()
result = mse.result()
print(result)