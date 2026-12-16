import numpy as np
import tensorflow as tf

x_train = np.random.rand(100).astype(np.float32)
y_train = ((x_train * 0.1) + 0.3)
x_test = np.random.rand(10).astype(np.float32)
y_test = ((x_test * 0.1) + 0.3)
model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=[1])])
model.compile(optimizer='sgd', loss='mse')
estimator_model = tf.keras.estimator.model_to_estimator(model)