# Task 1: import TensorFlow 2.19
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
input_data = np.random.random((10, 2))

# Task 3: Call the API tf.keras.metrics.MeanMetricWrapper
# tf.keras.metrics.MeanMetricWrapper(fn, name=None, dtype=None, **kwargs)
mean_metric = tf.keras.metrics.MeanMetricWrapper(
    (lambda x, y: tf.keras.losses.mean_absolute_error(x, y)), name='mae'
)
mean_metric.update_state(input_data, input_data)
mean_metric.reset_state()
mean_metric.update_state(input_data, input_data)
mean_metric.update_state(input_data, input_data)

print(mean_metric.result())