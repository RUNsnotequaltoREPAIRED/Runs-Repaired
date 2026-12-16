import tensorflow as tf

x = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
y = tf.constant([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=tf.float32)
loss = tf.losses.MeanAbsoluteError(reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='mean_absolute_error')
loss_value = loss(y, x)
print(loss_value)