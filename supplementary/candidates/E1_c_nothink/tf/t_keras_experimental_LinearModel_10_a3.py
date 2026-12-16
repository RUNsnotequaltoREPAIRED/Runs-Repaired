# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
X = np.random.rand(100, 1)
y = ((3 + (2 * X)) + np.random.randn(100, 1))

# Task 3: Call the API tf.keras.experimental.LinearModel
# Migrated: tf.keras.experimental.LinearModel -> tf.keras.experimental.LinearModel removed in Keras 3;
# use tf.keras.layers.Dense equivalent via Sequential
model = tf.keras.Sequential([tf.keras.layers.Dense(units=1)])
model.compile(optimizer='sgd', loss='mse')
model.fit(X, y, epochs=50, verbose=0)