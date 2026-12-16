import numpy as np
import tensorflow as tf

x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
y = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
loss = tf.losses.MeanSquaredLogarithmicError(reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE, name='mean_squared_logarithmic_error')
print(loss(x, y).numpy())