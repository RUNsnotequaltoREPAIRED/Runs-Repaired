"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.MeanSquaredError
tf.losses.MeanSquaredError(reduction=losses_utils.ReductionV2.AUTO,name='mean_squared_error')
"""
x = tf.constant([1.0, 2.0, 3.0], shape=[1, 3])
y = tf.constant([1.0, 2.0, 3.0], shape=[1, 3])
mse = tf.losses.MeanSquaredError(name='mean_squared_error')
mse_loss = mse(x, y)