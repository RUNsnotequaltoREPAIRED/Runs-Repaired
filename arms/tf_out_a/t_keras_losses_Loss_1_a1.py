import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
x = np.array([[0.2, 0.8, 0.1], [0.9, 0.1, 0.2]])
y = np.array([[0, 1, 0], [1, 0, 0]])

# Task 3: Call the API tf.keras.losses.Loss
loss = tf.keras.losses.Loss(reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE, name=None)