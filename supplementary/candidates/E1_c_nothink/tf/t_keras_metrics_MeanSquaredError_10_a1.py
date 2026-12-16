import tensorflow as tf
import numpy as np

input_data = np.random.randint(0, 100, (10,))
target_data = np.random.randint(0, 100, (10,))

mse = tf.keras.metrics.MeanSquaredError(name='mean_squared_error', dtype=None)
mse.update_state(input_data, target_data)
mse.result()
mse.reset_state()