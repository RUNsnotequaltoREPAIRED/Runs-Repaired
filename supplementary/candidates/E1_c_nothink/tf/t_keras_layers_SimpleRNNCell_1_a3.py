# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
timesteps = 100
input_features = 32
output_features = 64
inputs = tf.random.normal(shape=(timesteps, input_features))

# Task 3: Call the API tf.keras.layers.SimpleRNNCell
cell = tf.keras.layers.SimpleRNNCell(units=output_features)
state = cell.get_initial_state(batch_size=1, dtype=tf.float32)
(output, state) = cell(inputs, state)