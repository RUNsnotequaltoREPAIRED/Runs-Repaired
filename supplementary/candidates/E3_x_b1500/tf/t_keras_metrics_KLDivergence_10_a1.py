import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.KLDivergence
# tf.keras.metrics.KLDivergence(name='kullback_leibler_divergence', dtype=None)

y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
y_pred = np.array([[0.9, 0.05, 0.05], [0.5, 0.89, 0.6], [0.05, 0.01, 0.94]])

kld = tf.keras.metrics.KLDivergence()
kld.update_state(y_true, y_pred)
print("KL divergence:", float(kld.result()))

kld.reset_state()
kld.update_state(y_true, y_pred)
print("KL divergence after reset:", float(kld.result()))