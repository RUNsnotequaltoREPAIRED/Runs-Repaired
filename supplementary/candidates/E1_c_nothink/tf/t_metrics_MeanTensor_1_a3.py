# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
# Task 2: Generate input data
x = tf.random.uniform(shape=[10, 10], minval=1, maxval=10, dtype=tf.int32)
# Task 3: Call the API tf.keras.metrics.MeanTensor
mean_tensor = tf.keras.metrics.MeanTensor(name='mean_tensor', dtype=None, shape=None)

# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
# Task 2: Generate input data
x = tf.random.uniform(shape=[10, 10], minval=1, maxval=10, dtype=tf.int32)
# Task 3: Call the API tf.keras.metrics.MeanAbsoluteError
mean_absolute_error = tf.keras.metrics.MeanAbsoluteError(name='mean_absolute_error', dtype=None)