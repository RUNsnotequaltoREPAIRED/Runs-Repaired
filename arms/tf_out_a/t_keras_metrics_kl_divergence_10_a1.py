import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.75, 0.05, 0.2], [0.05, 0.85, 0.1], [0.1, 0.1, 0.8]])
# Task 3: Call the API tf.keras.losses.kl_divergence
kl_divergence = tf.keras.losses.kl_divergence(y_true, y_pred)
print(kl_divergence)