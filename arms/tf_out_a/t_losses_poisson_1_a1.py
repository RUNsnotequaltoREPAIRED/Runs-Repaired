"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.Poisson
tf.losses.Poisson(reduction='sum_over_batch_size', name='poisson')
"""
import numpy as np
import tensorflow as tf

y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
poisson = tf.losses.Poisson(reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='poisson')
loss = poisson(y_true, y_pred)
print(loss.numpy())