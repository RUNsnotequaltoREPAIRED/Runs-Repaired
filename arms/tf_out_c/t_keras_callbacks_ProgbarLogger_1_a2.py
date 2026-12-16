"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.ProgbarLogger
tf.keras.callbacks.ProgbarLogger(stateful_metrics=None)
"""
import tensorflow as tf
import numpy as np

input_data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))

logger = tf.keras.callbacks.ProgbarLogger()

model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(10, activation='softmax'))

model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(input_data, labels, epochs=10, batch_size=128, callbacks=[logger])