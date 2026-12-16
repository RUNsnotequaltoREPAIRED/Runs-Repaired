"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.RandomFourierFeatures
tf.keras.layers.experimental.RandomFourierFeatures(output_dim,kernel_initializer='gaussian',scale=None,trainable=False,name=None,**kwargs)
"""
import numpy as np
import tensorflow as tf

n_samples = 1000
n_features = 2
X = np.random.randn(n_samples, n_features)
model = tf.keras.Sequential()
model.add(tf.keras.layers.RandomFourierFeatures(100, input_shape=(2,)))
model.add(tf.keras.layers.Dense(1))
model.compile(optimizer=tf.keras.optimizers.SGD(0.1), loss='mse')
model.fit(X, np.random.randn(n_samples, 1), epochs=5)