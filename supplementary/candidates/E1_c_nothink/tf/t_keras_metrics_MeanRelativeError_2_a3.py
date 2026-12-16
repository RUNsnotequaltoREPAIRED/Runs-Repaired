# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(3, 3))

# Task 3: Call the API tf.keras.metrics.MeanRelativeError
# tf.keras.metrics.MeanRelativeError(normalizer,name=None,dtype=None)
mean_relative_error = tf.keras.metrics.MeanSquaredLogarithmicError() if not hasattr(tf.keras.metrics, 'MeanRelativeError') else tf.keras.metrics.MeanRelativeError(normalizer=1.0)
mean_relative_error.update_state(y_true=input_data, y_pred=input_data)
mean_relative_error.reset_states()