import tensorflow as tf

y_true = tf.constant([0.0, 1.0, 1.0, 0.0])
y_pred = tf.constant([1.0, 0.0, 0.0, 1.0])
mse = tf.keras.losses.mean_squared_logarithmic_error(y_true, y_pred)
print(mse)