import numpy as np
import tensorflow as tf

print(tf.__version__)

# Poisson metric
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]
poisson = tf.keras.metrics.Poisson(name='poisson')
poisson.update_state(y_true, y_pred)
print(poisson.result().numpy())

# Precision metric
y_true = [0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 0, 1, 1, 0, 0, 0]
precision = tf.keras.metrics.Precision()
precision.update_state(y_true, y_pred)
print(precision.result().numpy())