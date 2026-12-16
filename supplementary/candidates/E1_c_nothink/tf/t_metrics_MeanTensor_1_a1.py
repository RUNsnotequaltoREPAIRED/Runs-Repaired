import tensorflow as tf

x = tf.random.uniform(shape=[10, 10], minval=1, maxval=10, dtype=tf.int32)
mean_tensor = tf.keras.metrics.MeanTensor(name='mean_tensor', dtype=None, shape=None)

mean_absolute_error = tf.keras.metrics.MeanAbsoluteError(name='mean_absolute_error', dtype=None)