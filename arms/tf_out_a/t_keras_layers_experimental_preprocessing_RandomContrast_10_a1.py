# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data (RandomContrast expects rank-3 or rank-4 input)
input_data = np.random.random((1, 8, 8, 3)).astype(np.float32)

# Task 3: Call the API tf.keras.layers.RandomContrast
# tf.keras.layers.RandomContrast(factor, seed=None, **kwargs)
contrast = tf.keras.layers.RandomContrast(factor=0.3, seed=1)
contrast_output = contrast(input_data)
print(contrast_output)