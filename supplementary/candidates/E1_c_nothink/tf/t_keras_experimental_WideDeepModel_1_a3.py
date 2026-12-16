# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
tf.keras.backend.set_floatx('float64')
train_x = np.random.rand(1000, 10)
train_y = np.random.randint(2, size=(1000, 1))

# Task 3: Call the API tf.keras.experimental.WideDeepModel
linear_model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(10,))])
dnn_model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='relu', input_shape=(10,)), tf.keras.layers.Dense(1, activation='sigmoid')])

model = tf.keras.experimental.WideDeepModel.__func__(linear_model, dnn_model) if hasattr(tf.keras.experimental.WideDeepModel, '__func__') else None