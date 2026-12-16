import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
# Task 3: Call the API tf.keras.layers.LocallyConnected1D
x = tf.random.normal([2, 5, 8])
out = tf.keras.layers.Conv1D(filters=3, kernel_size=2)(x)