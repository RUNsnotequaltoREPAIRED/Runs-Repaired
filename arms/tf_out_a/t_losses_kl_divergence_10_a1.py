import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print(tf.__version__)

# Task 2: Generate input data
y_true = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
y_pred = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

# Task 3: Call the KLDivergence loss API (replaces removed tf.losses.kl_divergence)
y_true = tf.convert_to_tensor(y_true, dtype=tf.float32)
y_pred = tf.convert_to_tensor(y_pred, dtype=tf.float32)

# Clip to avoid log(0) -> NaN
epsilon = 1e-7
y_true_c = tf.clip_by_value(y_true, epsilon, 1.0)
y_pred_c = tf.clip_by_value(y_pred, epsilon, 1.0)

kl = tf.keras.losses.KLDivergence()
loss = kl(y_true_c, y_pred_c)

print(loss)