import numpy as np
import tensorflow as tf

x = np.array([[1], [2], [3], [4]], dtype=np.float32)
y = np.array([[2], [4], [6], [8]], dtype=np.float32)

def scheduler(epoch):
    if (epoch < 10):
        return 0.001
    else:
        return float(0.001 * tf.math.exp((0.1 * (10 - epoch))))
callbacks = tf.keras.callbacks.LearningRateScheduler(scheduler)
model = tf.keras.models.Sequential([tf.keras.layers.Dense(1, activation='linear', input_shape=(1,))])
model.compile(optimizer=tf.keras.optimizers.SGD(), loss='mse')
model.fit(x, y, epochs=50, callbacks=[callbacks])