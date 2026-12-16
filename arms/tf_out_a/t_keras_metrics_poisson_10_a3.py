import tensorflow as tf
import numpy as np

print(tf.__version__)

y_true = np.array([0, 1, 1, 1, 0, 1, 0], dtype=np.float32)
y_pred = np.array([0, 0, 1, 1, 0, 0, 0], dtype=np.float32)

poisson = tf.keras.metrics.Poisson(name='poisson')
poisson.update_state(y_true, y_pred)
print(poisson.result().numpy())

y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]

precision = tf.keras.metrics.Precision(thresholds=None, top_k=None, class_id=None, name=None)
precision.update_state(y_true, y_pred)
print(precision.result().numpy())