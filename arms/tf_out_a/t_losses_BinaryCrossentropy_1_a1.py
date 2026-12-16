import tensorflow as tf

y_true = tf.constant([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.float32)
y_pred = tf.constant([[0.9, 0.05, 0.05], [0.05, 0.89, 0.06], [0.05, 0.01, 0.94]], dtype=tf.float32)
loss = tf.losses.BinaryCrossentropy(from_logits=False, label_smoothing=0.0, axis=-1, reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='binary_crossentropy')
result = loss(y_true, y_pred)
print(result.numpy())