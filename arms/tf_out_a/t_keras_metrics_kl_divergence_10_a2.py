'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.kl_divergence
tf.keras.metrics.kl_divergence(y_true,y_pred)
'''
import numpy as np
import tensorflow as tf

y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.75, 0.05, 0.2], [0.05, 0.85, 0.1], [0.1, 0.1, 0.8]])
kl_divergence = tf.keras.losses.KLDivergence()(y_true, y_pred)
print(kl_divergence)