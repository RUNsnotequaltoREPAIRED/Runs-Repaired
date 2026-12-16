import numpy as np
import tensorflow as tf

x = np.linspace(0, 100, 1000)
y = (np.sin(x) + np.random.normal(0, 0.1, size=1000))
lr_schedule = tf.keras.experimental.CosineDecayRestarts(0.001, 100, name='cosine_decay_restarts')
optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule)
model = tf.keras.Sequential([tf.keras.layers.Dense(16, activation='relu'), tf.keras.layers.Dense(1)])
model.compile(optimizer=optimizer, loss='mse')
model.fit(x[:, np.newaxis], y, epochs=10)