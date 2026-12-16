"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.MeanMetricWrapper
tf.metrics.MeanMetricWrapper(fn,name=None,dtype=None,**kwargs)
"""
input_data = np.random.random((10, 2))
mean_metric = tf.metrics.MeanMetricWrapper(lambda x, y: tf.metrics.MeanAbsoluteError()(x, y), name='mae')
mean_metric.update_state(input_data, input_data)
mean_metric.reset_states()
mean_metric.update_state(input_data, input_data)
mean_metric.update_state(input_data, input_data)