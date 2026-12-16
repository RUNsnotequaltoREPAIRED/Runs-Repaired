# Task 1: import TensorFlow 2.10.0
import numpy as np
import tensorflow as tf

# Task 2: Generate input data
X = np.random.rand(100, 1)
y = (3 + 2 * X) + np.random.randn(100, 1)

# Task 3: Call the API tf.keras.experimental.LinearModel
from tensorflow.keras.experimental import LinearModel

model = LinearModel(units=1)
model.compile(optimizer='sgd', loss='mse')
model.fit(X, y, epochs=50, verbose=0)