import tensorflow as tf

y_true = tf.constant([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
y_pred = tf.constant([[0.9, 0.05, 0.05], [0.5, 0.89, 0.6]])
mean_squared_logarithmic_error = tf.metrics.mean_squared_logarithmic_error(y_true, y_pred)
print(mean_squared_logarithmic_error)