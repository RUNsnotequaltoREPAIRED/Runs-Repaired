# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
# Task 3: Call the API tf.metrics.MeanTensor
# tf.metrics.MeanTensor(name='mean_tensor',dtype=None,shape=None)
x = tf.random.uniform(shape=[10, 10], minval=1, maxval=10, dtype=tf.int32)
mean_tensor = tf.keras.metrics.Mean(name='mean_tensor', dtype=None)

# Task 2: Generate input data
# Task 3: Call the API tf.metrics.MeanAbsoluteError
# tf.metrics.MeanAbsoluteError(name='mean_absolute_error',dtype=None,shape=None)
x = tf.random.uniform(shape=[10, 10], minval=1, maxval=10, dtype=tf.int32)
mean_absolute_error = tf.keras.metrics.MeanAbsoluteError(name='mean_absolute_error', dtype=None)