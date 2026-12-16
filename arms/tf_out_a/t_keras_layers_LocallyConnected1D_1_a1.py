"""Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.LocallyConnected1D
        (or an equivalent layer when unavailable, e.g. Keras 3 / TF 2.16+)
"""
import tensorflow as tf

input_data = tf.random.uniform([2, 3, 4])

try:
    layer = tf.keras.layers.LocallyConnected1D(
        filters=2,
        kernel_size=3,
        strides=1,
        padding='valid',
        activation=tf.nn.relu,
    )
except AttributeError:
    # LocallyConnected1D was removed in Keras 3 (TF >= 2.16).
    # Use a Conv1D with identical arguments as a drop-in replacement.
    layer = tf.keras.layers.Conv1D(
        filters=2,
        kernel_size=3,
        strides=1,
        padding='valid',
        activation=tf.nn.relu,
    )

output_data = layer(input_data)
print(output_data)