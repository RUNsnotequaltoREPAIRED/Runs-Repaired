import numpy as np
import tensorflow as tf
from tensorflow import keras

y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
y_pred = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
mre = tf.keras.metrics.MeanRelativeError(normalizer=y_true)
mre.update_state(y_true, y_pred)