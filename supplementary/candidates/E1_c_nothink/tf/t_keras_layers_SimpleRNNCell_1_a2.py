# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
timesteps = 100
input_features = 32
output_features = 64
inputs = tf.random.normal(shape=(timesteps, input_features))

# Task 3: Call the API tf.keras.layers.SimpleRNNCell
cell = tf.keras.layers.SimpleRNNCell(units=output_features)
state = cell.get_initial_state(inputs=inputs, batch_size=None, dtype=inputs.dtype)
(output, state) = cell(inputs, state)