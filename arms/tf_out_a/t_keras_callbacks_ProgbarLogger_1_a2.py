# Task 1: import TensorFlow
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
import tensorflow as tf

# Task 2: Generate input data
input_data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))

# Task 3: Call the API tf.keras.callbacks.ProgbarLogger
logger = tf.keras.callbacks.ProgbarLogger(count_mode='steps')

model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(10, activation='softmax'))
model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(input_data, labels, epochs=10, batch_size=128, callbacks=[logger])