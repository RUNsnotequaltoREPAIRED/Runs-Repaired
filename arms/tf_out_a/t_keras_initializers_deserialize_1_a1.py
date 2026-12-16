import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print(tf.__version__)

# Task 2: Generate input data
input_data = np.array([[1, 2, 3], [4, 5, 6]])

# Task 3: Call the API tf.keras.initializers.deserialize
# tf.keras.initializers.deserialize(config, custom_objects=None)
initializer = tf.keras.initializers.deserialize(
    {'class_name': 'Zeros', 'config': {}}, custom_objects=None
)
print(initializer(shape=input_data.shape))