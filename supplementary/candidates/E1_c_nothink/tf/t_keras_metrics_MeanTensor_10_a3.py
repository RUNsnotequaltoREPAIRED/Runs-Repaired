# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(4, 5))

# Task 3: Call the API tf.keras.metrics.MeanTensor
mean_tensor = tf.keras.metrics.MeanTensor(name='mean_tensor', dtype=None, shape=(4, 5))
mean_tensor.update_state(input_data)