"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.MeanTensor
tf.keras.metrics.MeanTensor(name='mean_tensor',dtype=None,shape=None)
"""
import tensorflow as tf

input_data = tf.random.uniform(shape=(4, 5))
mean_tensor = tf.keras.metrics.MeanMetricWrapper(tf.reduce_mean, name='mean_tensor')
mean_tensor.update_state(input_data)
print(mean_tensor.result())