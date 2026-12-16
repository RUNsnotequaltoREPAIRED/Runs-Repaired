"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.initializers.deserialize
tf.keras.initializers.deserialize(config,custom_objects=None)
"""
import numpy as np
import tensorflow as tf

# Task 2: Generate input data
input_data = np.array([[1, 2, 3], [4, 5, 6]])

# Task 3: Call the API tf.keras.initializers.deserialize
# Note: In TF 2.19 (Keras 3), Zeros() takes no constructor arguments,
# so the config must not pass 'dtype'.
initializer = tf.keras.initializers.deserialize(
    {'class_name': 'Zeros', 'config': {}},
    custom_objects=None
)

print(input_data)
print(initializer(shape=input_data.shape))