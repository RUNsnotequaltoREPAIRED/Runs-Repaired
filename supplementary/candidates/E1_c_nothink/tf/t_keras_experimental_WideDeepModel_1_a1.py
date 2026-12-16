# Task 1: import TensorFlow 2.10.0
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Task 2: Generate input data
# Task 3: Call the API tf.keras.experimental.WideDeepModel
# tf.keras.experimental.WideDeepModel(linear_model,dnn_model,activation=None,**kwargs)
tf.keras.backend.set_floatx('float64')
train_x = np.random.rand(1000, 10)
train_y = np.random.randint(2, size=(1000, 1))
linear_model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(10,))])
dnn_model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='relu', input_shape=(10,)), tf.keras.layers.Dense(1, activation='sigmoid')])
inputs = tf.keras.Input(shape=(10,))
outputs = tf.keras.layers.Add()([linear_model(inputs), dnn_model(inputs)])
model = tf.keras.Model(inputs=inputs, outputs=outputs)