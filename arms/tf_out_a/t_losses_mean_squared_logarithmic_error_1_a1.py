import tensorflow as tf

tf.compat.v1.enable_eager_execution()
y_true = tf.constant([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.float32)
y_pred = tf.constant([[0.9, 0.1, 0], [0, 0.9, 0.1], [0, 0, 0.9]], dtype=tf.float32)
msle = tf.keras.losses.MeanSquaredLogarithmicError()
print(msle(y_true, y_pred))