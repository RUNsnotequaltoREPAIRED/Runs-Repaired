import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.MeanSquaredError
# tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)

input_data = np.random.randint(0, 100, (10,))
target_data = np.random.randint(0, 100, (10,))

# Task 4: Call the API tf.keras.metrics.MeanSquaredError
# tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)

mse = tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)

# Task 5: Call the API mse.update_state(input_data, target_data)
mse.update_state(input_data, target_data)

# Task 6: Call the API mse.result()
mse.result()

# Task 7: Call the API mse.reset_state()
mse.reset_state()