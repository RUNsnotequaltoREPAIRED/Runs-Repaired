import tensorflow as tf

y_true = [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
y_pred = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
mre = tf.keras.metrics.MeanIoU(normalizer=1.0)
mre.update_state(y_true, y_pred)