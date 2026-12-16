import numpy as np
import tensorflow as tf

y_true = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
y_pred = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
loss = tf.keras.losses.MeanSquaredLogarithmicError()(y_true, y_pred)
print(loss)