import tensorflow as tf
import numpy as np

x_data = np.array([1, 2, 3, 4, 5], dtype=np.float32)
y_data = np.array([1, 2, 3, 4, 5], dtype=np.float32)

model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=1, input_shape=(1,)))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.1), loss='mse')
model.fit(x_data, y_data, epochs=100)