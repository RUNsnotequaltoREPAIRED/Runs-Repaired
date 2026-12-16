import tensorflow as tf

print(tf.__version__)

# Task: tf.metrics.mean_squared_error(y_true, y_pred)
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
y_pred = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
mse = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
print(mse.numpy())

# Task: tf.metrics.mean_absolute_error(y_true, y_pred)
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
y_pred = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
mae = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
print(mae.numpy())