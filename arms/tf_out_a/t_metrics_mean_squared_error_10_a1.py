import tensorflow as tf
y_true = tf.constant([1, 0, 1, 0], shape=[2, 2])
y_pred = tf.constant([1, 1, 1, 0], shape=[2, 2])
mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
print(mse)