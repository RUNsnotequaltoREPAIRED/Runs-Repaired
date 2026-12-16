# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
inputs = tf.range(10)

# Task 3: Call the API tf.keras.layers.Rescaling
# tf.keras.layers.Rescaling(scale, offset=0.0, **kwargs)
outputs = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)

for i in range(10):
    print('{} --> {}'.format(inputs[i], outputs[i]))