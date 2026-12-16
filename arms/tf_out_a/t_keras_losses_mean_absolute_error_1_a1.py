import tensorflow as tf

y_true = tf.constant([1, 1, 0, 0])
y_pred = tf.constant([0.8, 0.9, 0.2, 0.1])
loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
print("mean_absolute_error:", loss)
loss_mse = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
print("mean_squared_error:", loss_mse)