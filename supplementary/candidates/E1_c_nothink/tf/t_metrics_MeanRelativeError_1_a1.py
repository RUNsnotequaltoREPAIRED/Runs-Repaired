'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.MeanRelativeError
tf.metrics.MeanRelativeError(normalizer,name=None,dtype=None)
'''
import tensorflow as tf
import numpy as np

y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
y_pred = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
mre = tf.keras.metrics.MeanRelativeError(normalizer=y_true)
mre.update_state(y_true, y_pred)