import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
x_train = np.random.rand(100).astype(np.float32)
y_train = (x_train * 0.1) + 0.3
x_test = np.random.rand(10).astype(np.float32)
y_test = (x_test * 0.1) + 0.3

model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=[1])])
model.compile(optimizer='sgd', loss='mse')

# Task 3: Call the API tf.keras.estimator.model_to_estimator
estimator_model = tf.compat.v1.keras.estimator.model_to_estimator(model)