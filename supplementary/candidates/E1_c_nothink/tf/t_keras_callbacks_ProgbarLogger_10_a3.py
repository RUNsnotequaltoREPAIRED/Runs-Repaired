# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
# Task 2: Generate input data
x = tf.random.uniform((1000,))
y = tf.random.uniform((1000,))
logger = tf.keras.callbacks.ProgbarLogger(stateful_metrics=None)
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Dense(1, input_dim=1))
model.compile(optimizer='sgd', loss='mse')
model.fit(x, y, epochs=10, batch_size=32, callbacks=[logger])