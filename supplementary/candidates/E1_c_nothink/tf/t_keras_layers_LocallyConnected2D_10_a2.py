import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LocallyConnected2D

# Task 2: Generate input data
input_data = np.random.random((1, 3, 3, 1))

# Task 3: Call the API
layer = LocallyConnected2D(1, 1)
output = layer(input_data)
print(output.shape)