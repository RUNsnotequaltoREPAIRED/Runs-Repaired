import numpy as np
import tensorflow as tf

y_true = np.random.randint(0, 2, size=(10, 2)).astype(np.float32)
y_pred = np.random.rand(10, 2).astype(np.float32)
loss = tf.keras.metrics.KLDivergence()(y_true, y_pred)
print(loss)