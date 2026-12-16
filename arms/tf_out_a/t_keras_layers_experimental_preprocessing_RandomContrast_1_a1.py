import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.layers.RandomContrast
# (tf.keras.layers.experimental.preprocessing.RandomContrast was moved to
#  tf.keras.layers.RandomContrast in newer TensorFlow versions)
input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
input_layer = tf.keras.layers.Input(shape=(3,))
output_layer = tf.keras.layers.RandomContrast(factor=0.2, seed=10)(input_layer)
model = tf.keras.Model(inputs=input_layer, outputs=output_layer)