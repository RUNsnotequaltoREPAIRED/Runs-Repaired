import tensorflow as tf

x = tf.constant([1.0, 2.0, 3.0], shape=[1, 3])
y = tf.constant([1.0, 2.0, 3.0], shape=[1, 3])
mse = tf.losses.MeanSquaredError(reduction='sum_over_batch_size', name='mean_squared_error')
mse_loss = mse(x, y)
print(mse_loss)