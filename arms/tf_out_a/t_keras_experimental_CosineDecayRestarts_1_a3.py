"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.CosineDecayRestarts
tf.keras.experimental.CosineDecayRestarts(initial_learning_rate,first_decay_steps,t_mul=2.0,m_mul=1.0,alpha=0.0,name=None)
"""
import numpy as np
import tensorflow as tf

x = np.linspace(0, 100, 1000)
y = (np.sin(x) + np.random.normal(0, 0.1, size=1000))
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(0.001, 100, name='cosine_decay_restarts')
optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule)
model = tf.keras.Sequential([tf.keras.layers.Dense(16, activation='relu'), tf.keras.layers.Dense(1)])
model.compile(optimizer=optimizer, loss='mse')
model.fit(x[:, np.newaxis], y, epochs=10)