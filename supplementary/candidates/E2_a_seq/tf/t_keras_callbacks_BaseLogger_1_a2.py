"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.BaseLogger
tf.keras.callbacks.BaseLogger(stateful_metrics=None)
"""
import numpy as np
import tensorflow as tf

# Task 2: Generate input data
x_train = np.random.random((1000, 32))
y_train = np.random.random((1000, 10))
x_val = np.random.random((200, 32))
y_val = np.random.random((200, 10))
x_test = np.random.random((200, 32))
y_test = np.random.random((200, 10))

# Task 3: Call the API tf.keras.callbacks.BaseLogger
logger = tf.keras.callbacks.BaseLogger(stateful_metrics=None)

model = tf.keras.Sequential()
model.add(tf.keras.Input(shape=(32,)))
model.add(tf.keras.layers.Dense(32, activation='relu'))
model.add(tf.keras.layers.Dense(10, activation='softmax'))

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train,
          validation_data=(x_val, y_val),
          epochs=2,
          batch_size=32,
          callbacks=[logger],
          verbose=2)

model.evaluate(x_test, y_test, verbose=2)