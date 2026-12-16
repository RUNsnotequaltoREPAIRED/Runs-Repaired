import numpy as np
import tensorflow as tf

y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
loss = tf.keras.losses.MeanAbsolutePercentageError(reduction=tf.keras.losses.Reduction.AUTO, name='mean_absolute_percentage_error')
result = loss(y_true, y_pred)
print(result.numpy())