import tensorflow as tf
import numpy as np

x_train = np.array([1, 2, 3, 4], dtype=np.float32)
y_train = np.array([0, -1, -2, -3], dtype=np.float32)

optimizer = tf.optimizers.get(identifier='SGD')
model = tf.keras.Sequential([tf.keras.layers.Dense(units=1, input_shape=[1])])
model.compile(loss='mse', optimizer=optimizer)
model.fit(x_train, y_train, epochs=500)
model.predict(np.array([5.0], dtype=np.float32))