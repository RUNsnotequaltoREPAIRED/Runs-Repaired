# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
y_true = tf.nn.softmax(np.random.randn(10, 1).astype(np.float32))
y_pred = tf.nn.softmax(np.random.randn(10, 1).astype(np.float32))

# Task 3: Call the API tf.keras.losses.KLDivergence
kl = tf.keras.losses.KLDivergence()(y_true, y_pred)
print(kl)