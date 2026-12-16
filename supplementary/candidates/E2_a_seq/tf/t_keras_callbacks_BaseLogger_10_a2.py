"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.BaseLogger
tf.keras.callbacks.BaseLogger(stateful_metrics=None)
"""
import numpy as np
import tensorflow as tf

input_data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))
logger = tf.keras.callbacks.BaseLogger(stateful_metrics=None)
model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='softmax'), tf.keras.layers.Dense(10, activation='softmax')])
model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss=tf.keras.losses.categorical_crossentropy, metrics=['accuracy'])
model.fit(input_data, labels, epochs=1, batch_size=32, callbacks=[logger], verbose=0)