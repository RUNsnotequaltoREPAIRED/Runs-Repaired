import numpy as np
import tensorflow as tf
from tensorflow.keras.experimental import WideDeepModel
tf.keras.backend.set_floatx('float64')
train_x = np.random.rand(1000, 10)
train_y = np.random.randint(2, size=(1000, 1))
linear_model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(10,))])
dnn_model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='relu', input_shape=(10,)), tf.keras.layers.Dense(1, activation='sigmoid')])
model = WideDeepModel(linear_model, dnn_model, activation=None)