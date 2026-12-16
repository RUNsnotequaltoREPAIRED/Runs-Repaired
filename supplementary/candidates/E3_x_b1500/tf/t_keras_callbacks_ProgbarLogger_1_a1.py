import numpy as np
import tensorflow as tf

input_data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))
logger = tf.keras.callbacks.ProgbarLogger(stateful_metrics=None)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(10, activation='softmax'))
model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(input_data, labels, epochs=10, batch_size=128, callbacks=[logger])