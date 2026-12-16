import numpy as np
import tensorflow as tf

'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.models.Sequential
tf.keras.models.Sequential(layers=None,name=None)
'''
train_x = np.random.rand(100).astype(np.float32)
train_y = ((train_x * 0.1) + 0.3)
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Dense(units=1, input_dim=1))
sgd = tf.keras.optimizers.SGD(learning_rate=0.5)
model.compile(optimizer=sgd, loss='mse')
for step in range(301):
    cost = model.train_on_batch(train_x, train_y)