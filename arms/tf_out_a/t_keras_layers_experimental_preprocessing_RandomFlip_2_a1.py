import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.layers.RandomFlip
# tf.keras.layers.RandomFlip(mode="horizontal_and_vertical", seed=None, **kwargs)
inputs = tf.random.normal([10, 32, 32, 3])
flip = tf.keras.layers.RandomFlip(mode="horizontal_and_vertical", seed=None)
outputs = flip(inputs)
print(outputs.shape)