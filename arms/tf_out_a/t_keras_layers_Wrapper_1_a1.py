# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data (batch, timesteps, features)
input_data = tf.random.normal([32, 10, 100])

# Task 3: Call the API tf.keras.layers.Wrapper(layer, **kwargs)
# tf.keras.layers.Wrapper is an abstract base class, so we use a concrete
# subclass (TimeDistributed) to wrap the layer.
dense = tf.keras.layers.Dense(100)
dense_wrapper = tf.keras.layers.Wrapper.__new__(tf.keras.layers.TimeDistributed)
dense_wrapper.__init__(dense)

output_data = dense_wrapper(input_data)
print(output_data.shape)