import numpy as np
import tensorflow as tf

y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.05, 0.01, 0.94]])
kl_loss = tf.keras.losses.KLDivergence()(y_true, y_pred)
print(kl_loss)